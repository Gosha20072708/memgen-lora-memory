"""
validate.py — независимая проверка сгенерированного датасета (без LLM).

Блоки проверок:
  A. Корректность меток: ответ каждого запроса заново выводится из графа мира
     и таблиц знаний (не из кода генератора) — ловит баги генератора.
  B. Гигиена: утечка ответа в вопрос, дубли, уникальность и «расстояние» имён.
  C. Распределения: типы, число шагов, баланс yes/no, доля самого частого ответа.
  D. Разнообразие: число разных «скелетов» вопросов (имена заменены на X).
  E. Сложность поиска: Recall@k / All-Evidence@10 / медианный ранг золотой ячейки
     под BM25 и TF-IDF — показывает, где «обычный RAG» должен ломаться.

Запуск: python validate.py --data data
"""
import argparse
import json
import re
import statistics
from collections import Counter, defaultdict

from generator import lexical_ranks, ref
from knowledge import dish_verdict, feature_supported, local_time
from templates import REL, UNKNOWN


def load(data):
    world = json.load(open(f"{data}/world.json"))
    cells = [json.loads(l) for l in open(f"{data}/cells.jsonl")]
    qs = [json.loads(l) for l in open(f"{data}/queries.jsonl")]
    return world, cells, qs


def edit_distance(a, b):
    """Классический Левенштейн (для проверки похожести имён)."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def check_labels(world, cells, qs):
    """A. Пересчитываем ответ по золотым ячейкам. Возвращает список ошибок."""
    cell = {c["id"]: c for c in cells}
    facts = {(s, r): o for s, r, o in world["facts"]}
    names = {e["name"].lower() for e in world["entities"].values() if e["type"] != "user"}  # персона «me» — не имя
    errors = []
    for q in qs:
        g = [cell[x] for x in q["gold"]]
        t, a = q["type"], q["answer"]
        try:
            if t in ("direct", "paraphrase"):
                assert g[0]["answer"] == a
                if g[0]["s"] != "USER":   # подлежащее должно быть названо в вопросе
                    assert ref(world, g[0]["s"]).lower() in q["question"].lower()
            elif t == "multihop":
                # ячейки образуют цепочку: объект шага k = подлежащее шага k+1
                for c1, c2 in zip(g, g[1:]):
                    assert c1["o"] == c2["s"], "chain broken"
                assert g[-1]["answer"] == a
                assert len(g) == q["hops"]
                if g[0]["s"] != "USER":
                    assert ref(world, g[0]["s"]).lower() in q["question"].lower()
                # промежуточные сущности НЕ должны быть названы в вопросе
                for c in g[:-1]:
                    nm = world["entities"][c["o"]]["name"].lower()
                    assert nm not in q["question"].lower(), "intermediate leaked"
            elif t in ("bridge_named", "indirect_persona", "multihop_bridge"):
                last = g[-1]
                for c1, c2 in zip(g, g[1:]):
                    assert c1["o"] == c2["s"], "chain broken"
                b = q["bridge"]
                if "dish" in b:
                    assert last["rel"] in ("person.diet", "user.diet")
                    assert dish_verdict(b["dish"], [last["o"]]) == a and b["dish"] in q["question"]
                elif "hour_msk" in b:
                    assert last["rel"] in ("person.city", "user.home_city", "user.parents_city")
                    assert local_time(b["hour_msk"], last["o"]) == a and f"{b['hour_msk']}:00" in q["question"]
                else:
                    val = last["o"] if last["rel"] != "user.python" else f"Python {last['o']}"
                    ver = val.rsplit(" ", 1)[1]
                    from knowledge import RUNTIME_FEATURES, DB_FEATURES
                    fam = val.rsplit(" ", 1)[0]
                    table = RUNTIME_FEATURES.get(fam) or DB_FEATURES.get(fam)
                    assert feature_supported(ver, table[b["feature"]]) == a and b["feature"] in q["question"]
            elif t == "negative":
                assert a == UNKNOWN and not q["gold"]
                if q["subtype"] in ("missing_attr", "broken_chain"):
                    e, r = q["missing"]
                    assert (e, r) not in facts
                if q["subtype"] in ("unknown_entity", "near_miss"):
                    # ни одно существующее имя не должно быть упомянуто как подлежащее
                    hit = [n for n in names if re.search(r"\b" + re.escape(n) + r"\b", q["question"].lower())]
                    assert not hit, f"existing name in negative: {hit}"
        except AssertionError as ex:
            errors.append((q["id"], t, str(ex), q["question"]))
    return errors


def check_write_data(world, cells, qs):
    """Проверки данных записи: посторонние вопросы не совпадают с тестовыми,
    выдуманные имена не существуют, ни один «посторонний» вопрос не совпадает
    с видимым вопросом самой ячейки (иначе цели записи противоречили бы друг другу)."""
    test_q = {q["question"] for q in qs}
    names = [e["name"].lower() for e in world["entities"].values() if e["type"] != "user"]
    leak = sum(q in test_q for c in cells for q, _ in c.get("write_neg", []) + c.get("write_steps", []))
    clash = sum(q in {x for x, _ in c["write_qa"]} for c in cells for q, _ in c.get("write_neg", []))
    from templates import REL as _R
    return {"write_neg_total": sum(len(c.get("write_neg", [])) for c in cells),
            "write_steps_total": sum(len(c.get("write_steps", [])) for c in cells),
            "write_questions_equal_to_test_questions": leak,
            "write_neg_clash_with_own_seen_qa": clash,
            "tpl_split_missing": sum("tpl_split" not in q for q in qs)}


def skeleton(q, world):
    """Вопрос с заменой всех имён/чисел на X — для подсчёта разнообразия шаблонов."""
    s = q["question"]
    for e in sorted(world["entities"].values(), key=lambda e: -len(e["name"])):
        s = s.replace(e["name"], "X")
    s = re.sub(r"\d+", "N", s)
    return s


def retrieval_stats(cells, qs):
    """E. Однораундовый поиск по тексту ячеек: где золотые ячейки в выдаче."""
    rb, rt = lexical_ranks(cells, [q["question"] for q in qs])
    res = defaultdict(lambda: defaultdict(list))
    near = defaultdict(list)
    for q, a, b in zip(qs, rb, rt):
        key = q["type"] if q["type"] not in ("multihop",) else f"multihop_{q['hops']}"
        for name, ranks in (("bm25", a), ("tfidf", b)):
            if q["gold"]:
                rs = [ranks[g] for g in q["gold"]]
                res[key][f"{name}_R@10"].append(sum(r <= 10 for r in rs) / len(rs))
                res[key][f"{name}_AllEv@10"].append(float(all(r <= 10 for r in rs)))
                res[key][f"{name}_medrank"].append(statistics.median(rs))
            elif q.get("distractors"):
                # для негативов: попадает ли «похожая» сущность в top-1 (жёсткий негатив)
                top1 = min(ranks, key=ranks.get)
                near[f"{name}_{q['subtype']}_distractor_top1"].append(float(top1 in q["distractors"]))
    out = {}
    for k, d in res.items():
        out[k] = {m: round(sum(v) / len(v), 3) if "medrank" not in m else statistics.median(v)
                  for m, v in d.items()}
    out["negatives"] = {k: round(sum(v) / len(v), 3) for k, v in near.items()}
    return out


def main(data):
    world, cells, qs = load(data)
    rep = {}
    # A
    errs = check_labels(world, cells, qs)
    rep["label_errors"] = len(errs)
    rep["label_error_examples"] = errs[:5]
    # B
    names = [e["name"] for e in world["entities"].values() if e["type"] != "user"]
    rep["names_unique"] = len(names) == len(set(n.lower() for n in names))
    dists = sorted((edit_distance(a.lower(), b.lower()), a, b) for i, a in enumerate(names) for b in names[i + 1:])
    rep["closest_name_pairs"] = dists[:6]
    rep["leakage"] = sum(1 for q in qs if q["answer"] not in ("yes", "no", UNKNOWN)
                         and re.search(r"\b" + re.escape(q["answer"].lower()) + r"\b", q["question"].lower()))
    rep["duplicate_questions"] = len(qs) - len(set(q["question"] for q in qs))
    # C
    rep["n_cells"], rep["n_queries"] = len(cells), len(qs)
    rep["by_type"] = Counter(q["type"] for q in qs)
    rep["by_subtype"] = Counter(f"{q['type']}/{q['subtype']}" for q in qs)
    rep["hops"] = Counter(q["hops"] for q in qs if q["type"] in ("multihop", "multihop_bridge"))
    yn = Counter(q["answer"] for q in qs if q["answer"] in ("yes", "no"))
    rep["yes_no_balance"] = dict(yn)
    top_share = {}
    for t in rep["by_type"]:
        c = Counter(q["answer"] for q in qs if q["type"] == t)
        a, n = c.most_common(1)[0]
        top_share[t] = (a, round(n / sum(c.values()), 3))
    rep["most_common_answer_share"] = top_share
    rep["cells_by_relation"] = Counter(c["rel"] for c in cells)
    # D
    sk = defaultdict(set)
    for q in qs:
        sk[q["type"]].add(skeleton(q, world))
    rep["distinct_skeletons"] = {t: len(v) for t, v in sk.items()}
    # E
    rep["retrieval_single_round"] = retrieval_stats(cells, qs)
    # F
    rep["write_data"] = check_write_data(world, cells, qs)
    rep["tpl_split"] = Counter(f"{q['type']}/{q.get('tpl_split')}" for q in qs)
    return rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    args = ap.parse_args()
    rep = main(args.data)
    json.dump(rep, open(f"{args.data}/validation.json", "w"), indent=1, default=str)
    for k, v in rep.items():
        print(f"{k}: {v}")
