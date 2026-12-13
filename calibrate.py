"""
calibrate.py — подбор порогов на DEV-мире (другой сид), а не на тесте.

  python calibrate.py --dev_seed 8 --out calib.json

1) gate  — порог уверенности классификатора отношений (address.HybridAddresser):
           максимизируем top-1 точность адресации всех шагов позитивных запросов dev-мира.
2) tau   — порог BM25-score лучшего адреса для «отказа без чтения памяти»:
           (а) tau_defer  — для старого метода *_defer (по всем запросам);
           (б) tau_unlinked — для нового каскада: применяется ТОЛЬКО когда сущность
               не найдена (по запросам dev-мира без найденной сущности).
           Критерий — сбалансированная точность (позитив пропущен / негатив отсечён).
Классификатор обучается на мирах 4001-4040 (как в evaluate.py).
"""
import argparse
import json

import generator
from address import EntityLinker, HybridAddresser, RelationClassifier, training_rows
from evaluate import Retriever

TRAIN_SEEDS = range(4001, 4041)


def train_classifier(test_seed=7, test_cells=None, test_linker=None):
    ev = generator.build_dataset(test_seed)[0]
    forbid = [e["name"] for e in ev["entities"].values()]
    train = [generator.build_dataset(s, forbidden_names=forbid) for s in TRAIN_SEEDS]
    return RelationClassifier().fit(training_rows(train, test_cells, test_linker))


def best_tau(scores):
    """scores: [(score, is_positive)] -> (balanced acc, tau)."""
    best = (0, None)
    for tau in sorted(set(round(x, 2) for x, _ in scores)):
        pos = [x >= tau for x, g in scores if g]
        neg = [x < tau for x, g in scores if not g]
        if not pos or not neg:
            continue
        b = (sum(pos) / len(pos) + sum(neg) / len(neg)) / 2
        if b > best[0]:
            best = (round(b, 3), tau)
    return best


def main(dev_seed, out):
    world, cells, _, qs, _ = generator.build_dataset(dev_seed)
    lk = EntityLinker(world)
    clf = train_classifier(test_cells=cells, test_linker=lk)
    bm = Retriever(cells, "bm25multi")
    cell = {c["id"]: c for c in cells}
    res = {}
    for gate in [0.0, 0.3, 0.5, 0.7, 0.9, 1.01]:
        ha = HybridAddresser(world, cells, clf, bm, gate=gate)
        ok = []
        for q in qs:
            for h, g in enumerate(q["gold"]):
                step = None if h == 0 else cell[q["gold"][h - 1]]["answer"]
                if h > 0 and lk.link_step(step) is None:
                    break                          # шаг-атрибут (мостик): дальше ячейку не меняем
                cand, _ = ha.candidates(q["question"], h + 1, step, used=q["gold"][:h])
                ok.append(cand[0] == g)
        res[gate] = round(sum(ok) / len(ok), 4)
    gate = max(res, key=lambda g: (res[g], -abs(g - 0.5)))
    # p_floor: когда первый кандидат неверен (позитив) — p отношения правильной ячейки
    # (её надо ПРОПУСТИТЬ на проверку); для негативов «факта нет»/«цепочка оборвана» —
    # p запасных кандидатов (их надо ОТСЕЧЬ). Берём порог с лучшей сбалансированной точностью.
    ha = HybridAddresser(world, cells, clf, bm, gate=gate)
    allow, block = [], []
    for q in qs:
        cand, info = ha.candidates(q["question"], 1)
        if not info.get("linked") or not info.get("p"):
            continue
        if q["gold"]:
            g = q["gold"][0]
            if cand[0] != g and g in cand[:3]:
                allow.append(info["p"][cell[g]["rel"]])
        elif q["subtype"] in ("missing_attr", "broken_chain"):
            block += [info["p"].get(cell[c]["rel"], 0) for c in cand[1:3] if c in cell]
    best_pf = (0, 0.0)
    for pf in [0.0, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5]:
        a = sum(x >= pf for x in allow) / max(1, len(allow))
        b = sum(x < pf for x in block) / max(1, len(block))
        if (a + b) / 2 > best_pf[0]:
            best_pf = ((a + b) / 2, pf)
    sc_all = [(bm.top_score(q["question"]), bool(q["gold"])) for q in qs]
    sc_unl = [(bm.top_score(q["question"]), bool(q["gold"])) for q in qs if lk.link(q["question"])[0] is None]
    b_all, t_all = best_tau(sc_all)
    b_unl, t_unl = best_tau(sc_unl) if any(g for _, g in sc_unl) else (None, float("inf"))
    # если на dev нет позитивов без найденной сущности, порог для них подобрать не из чего:
    # берём общий порог tau_defer — такие запросы с сильным лексическим совпадением всё
    # равно пойдут на проверку ячейками, а не будут отброшены сразу
    t_used = t_unl if b_unl is not None else t_all
    rep = {"dev_seed": dev_seed, "gate_top1_by_value": res, "gate": gate, "tau_unlinked_used": t_used,
           "p_floor": best_pf[1], "p_floor_balanced_acc": round(best_pf[0], 3),
           "p_floor_n_allow": len(allow), "p_floor_n_block": len(block),
           "tau_defer": t_all, "tau_defer_balanced_acc": b_all,
           "tau_unlinked": t_unl, "tau_unlinked_balanced_acc": b_unl,
           "n_unlinked_dev": len(sc_unl), "n_unlinked_dev_positive": sum(g for _, g in sc_unl)}
    json.dump(rep, open(out, "w"), indent=1)
    print(rep)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev_seed", type=int, default=8)
    ap.add_argument("--out", default="calib.json")
    a = ap.parse_args()
    main(a.dev_seed, a.out)
