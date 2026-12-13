"""
make_report.py — собирает data/validation.json, results/summary.json и
results/standin.json в markdown-отчёт с таблицами (results/report.md).
Все числа берутся из этих файлов, ничего не считается «на глаз».

Запуск: python make_report.py --data data --res results_final
"""
import argparse
import json
import os

TYPES = ["direct", "paraphrase", "multihop_2", "multihop_3", "multihop_4", "bridge_named",
         "indirect_persona", "multihop_bridge"]
NEG = ["negative/unknown_entity", "negative/near_miss", "negative/missing_attr", "negative/broken_chain"]
SERVICE = ("write", "locality", "address_only_methods")


def table(header, rows):
    out = "| " + " | ".join(header) + " |\n|" + "|".join("---" for _ in header) + "|\n"
    for r in rows:
        out += "| " + " | ".join(str(x) for x in r) + " |\n"
    return out


def fmt(x):
    return "—" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))


def load_runs(res_list):
    """res_list: ['results_v1:v1', 'results_v2:v2'] -> объединённый summary с метками банка."""
    merged, addr_only, meta = {}, set(), {}
    for item in res_list:
        path, label = item.split(":") if ":" in item else (item, "")
        s = json.load(open(f"{path}/summary.json"))
        tag = f" [{label}]" if label else ""
        for m, v in s.items():
            if m in SERVICE:
                continue
            merged[m + tag] = v
            if m in s.get("address_only_methods", []):
                addr_only.add(m + tag)
        meta[label or path] = {"write": s.get("write", {}), "locality": s.get("locality", {}), "path": path}
    return merged, addr_only, meta


def bootstrap(path, n_boot=1000, seed=0):
    """Доля верных и 95% интервал по сырым ответам метода (позитивные/негативные/все)."""
    import random
    rows = [json.loads(l) for l in open(path)]
    rng = random.Random(seed)
    out = []
    for sel in (lambda r: r["type"] != "negative", lambda r: r["type"] == "negative", lambda r: True):
        ok = [r["ok"] for r in rows if sel(r)]
        stats = sorted(sum(rng.choice(ok) for _ in ok) / len(ok) for _ in range(n_boot))
        out.append(f"{sum(ok)/len(ok):.3f} [{stats[int(0.025*n_boot)]:.3f}; {stats[int(0.975*n_boot)]:.3f}]")
    return out


def main(data, res_list, out):
    v = json.load(open(f"{data}/validation.json"))
    s, addr_only, meta = load_runs(res_list)
    raw_paths = {}
    for item in res_list:
        path, label = item.split(":") if ":" in item else (item, "")
        for m in json.load(open(f"{path}/summary.json")):
            if os.path.exists(f"{path}/raw_{m}.jsonl"):
                raw_paths[m + (f" [{label}]" if label else "")] = f"{path}/raw_{m}.jsonl"
    methods = list(s)
    answered = [m for m in methods if m not in addr_only]
    res = meta[next(iter(meta))]["path"]
    md = "# Пилот генератора и LoRA-памяти: результаты\n\n"

    md += "## 1. Валидация генератора (без LLM)\n\n"
    md += table(["проверка", "значение"], [
        ["ячеек / запросов", f"{v['n_cells']} / {v['n_queries']}"],
        ["ошибок в метках (ответ пересчитан из графа)", v["label_errors"]],
        ["утечка ответа в вопрос", v["leakage"]],
        ["дубли вопросов", v["duplicate_questions"]],
        ["баланс yes/no", v["yes_no_balance"]],
        ["доля самого частого ответа по типам", v["most_common_answer_share"]],
        ["разных «скелетов» вопросов по типам", v["distinct_skeletons"]],
    ])
    rs = v["retrieval_single_round"]
    md += "\nОднораундовый поиск по тексту ячеек (BM25), без генерации:\n\n"
    md += table(["тип", "Recall@10", "All-Evidence@10", "медианный ранг золотой ячейки"],
                [[g, rs[g]["bm25_R@10"], rs[g]["bm25_AllEv@10"], rs[g]["bm25_medrank"]] for g in TYPES if g in rs])

    if os.path.exists(f"{res}/standin.json") or os.path.exists("results_final/standin.json"):
        res = res if os.path.exists(f"{res}/standin.json") else "results_final"
        st = json.load(open(f"{res}/standin.json"))
        md += "\n## 2. Что умеет модель-заменитель LLM (≈4M параметров, обучена с нуля)\n\n"
        md += table(["проверка", "доля верных"], [[k, v_] for k, v_ in st.items()])

    md += "\n## 3. Answer Accuracy методов, которые отвечают из весов (LoRA)\n\n"
    md += table(["метод"] + TYPES + ["все позитивные"],
                [[m] + [fmt(s[m].get(g, {}).get("acc")) for g in TYPES] + [fmt(s[m]["ALL_POSITIVE"]["acc"])]
                 for m in answered])

    md += "\n## 4. Негативы: доля верных 'unknown' по подтипам и ложные отказы на позитивных\n\n"
    md += table(["метод"] + [n.split("/")[1] for n in NEG] + ["все негативные", "'unknown' на позитивных"],
                [[m] + [fmt(s[m].get(n, {}).get("acc")) for n in NEG] + [fmt(s[m]["ALL_NEGATIVE"]["acc"]),
                 fmt(s[m]["ALL_POSITIVE"].get("abstain_on_positive"))] for m in answered])

    md += "\n## 5. Адресация: Recall / All-Evidence по набору ячеек, который метод нашёл или включил\n\n"
    md += ("У RAG это top-10, у long_context — все ячейки, у LoRA-методов — включённые ячейки "
           "(1 у top1, 3 у kv_lora_latent, до 4 у многораундовых).\n\n")
    md += table(["метод"] + TYPES,
                [[m] + [f"{fmt(s[m].get(g, {}).get('recall'))} / {fmt(s[m].get(g, {}).get('all_evidence'))}"
                        for g in TYPES] for m in methods])

    md += "\n## 6. Стоимость (среднее на запрос)\n\n"
    md += table(["метод", "токенов промпта", "вызовов LM / раундов", "секунд на CPU", "ответ генерировался"],
                [[m, s[m]["ALL"]["prompt_tokens"], f"{s[m]['ALL']['lm_calls']} / {s[m]['ALL']['rounds']}",
                  s[m]["ALL"]["sec"], "нет (только адресация)" if m in addr_only else "да"] for m in methods])

    md += "\n## 7. Честность: точность по видимым (seen) и отложенным (held) шаблонам\n\n"
    md += ("seen — форма вопроса встречалась при записи ячеек / обучении адресации; held — нет.\n\n")
    sp = ["direct@seen", "paraphrase@held", "multihop@seen", "multihop@held", "bridge_named@seen",
          "bridge_named@held", "indirect_persona@seen", "indirect_persona@held",
          "multihop_bridge@seen", "multihop_bridge@held"]
    md += table(["метод"] + sp, [[m] + [fmt(s[m].get(g, {}).get("acc")) for g in sp] for m in answered])

    md += "\n## 8. Запись в память и локальность (по банкам LoRA)\n\n"
    keys = sorted({k for m in meta.values() for k in list(m["write"]) + [f"locality: {x}" for x in m["locality"]]})
    md += table(["показатель"] + list(meta),
                [[k] + [m["write"].get(k, m["locality"].get(k.replace("locality: ", ""), "—")) for m in meta.values()]
                 for k in keys])
    md += "\n## 9. 95% бутстреп-интервалы (1000 повторов) для общей точности\n\n"
    md += ("Разница меньше ширины интервала — не повод делать вывод; по отдельным типам "
           "запросов (n = 25–90) интервалы ещё шире.\n\n")
    md += table(["метод", "позитивные", "негативные", "все"], [[m] + bootstrap(raw_paths[m]) for m in answered
                                                              if m in raw_paths])
    open(out, "w").write(md)
    print(md)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--res", nargs="+", default=["results"],
                    help="папки с summary.json, можно с меткой: results_v1:v1 results_v2:v2")
    ap.add_argument("--out", default="report.md")
    a = ap.parse_args()
    main(a.data, a.res, a.out)
