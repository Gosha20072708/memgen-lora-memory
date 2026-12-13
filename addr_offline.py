"""Офлайн-проверка адресации: top-1 на каждом шаге цепочки при правильном (золотом) предыдущем шаге.
Запуск из корня проекта: python addr_offline.py"""
import sys, json, math, collections
import generator
from address import EntityLinker, HybridAddresser
from calibrate import train_classifier
from evaluate import Retriever
calib = json.load(open("calib.json"))
world = json.load(open("data/world.json"))
cells = [json.loads(l) for l in open("data/cells.jsonl")]
qs = [json.loads(l) for l in open("data/queries.jsonl")]
lk = EntityLinker(world)
clf = train_classifier(test_cells=cells, test_linker=lk)
bm = Retriever(cells, "bm25multi")
ha = HybridAddresser(world, cells, clf, bm, gate=calib["gate"])
cell = {c["id"]: c for c in cells}

def wilson(k, n, z=1.96):
    # 95% интервал Уилсона для доли k/n (корректен и при k = n)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return round(c - h, 2), round(c + h, 2)

res = collections.defaultdict(list); clus = collections.defaultdict(list); errs = collections.defaultdict(list)
res_bm = collections.defaultdict(list)                               # для сравнения: BM25 по ключам ячеек
for q in qs:
    if q["type"] != "multihop":
        continue
    for h, g in enumerate(q["gold"]):
        step = None if h == 0 else cell[q["gold"][h - 1]]["answer"]   # ЗОЛОТОЙ предыдущий шаг
        cand, info = ha.candidates(q["question"], h + 1, step, used=q["gold"][:h])
        key = (q["hops"], h + 1)
        res[key].append(cand[0] == g)
        # BM25 (несколько ключей на ячейку): запрос = вопрос + предыдущий шаг, уже прочитанные ячейки пропускаем
        bm1 = next(i for i in bm.rank(q["question"] + (" " + step if step else "")) if i not in q["gold"][:h])
        res_bm[key].append(bm1 == g)
        eid = cell[g]["s"]
        clus[key].append(len(ha.by_subj[eid]))                      # сколько ячеек в кластере сущности
        if cand[0] != g:
            errs[key].append((q["question"], cell[g]["rel"], cell[cand[0]]["rel"]))
print("цепочка шагов | шаг | верно/всего | доля | 95% интервал | ср. размер кластера | доля у BM25")
for k in sorted(res):
    v = res[k]; b = res_bm[k]
    print(k, f"{sum(v)}/{len(v)}", round(sum(v) / len(v), 2), wilson(sum(v), len(v)),
          round(sum(clus[k]) / len(clus[k]), 1), round(sum(b) / len(b), 2))
print("\nОшибки 2-шаговых на шаге 2 (нужное отношение -> выбранное):")
for e in errs[(2, 2)][:8]:
    print(" ", e)
print("\nЧто спрашивают на шаге 4 у 4-шаговых (отношение: число):",
      collections.Counter(cell[q["gold"][3]]["rel"] for q in qs if q["type"] == "multihop" and q["hops"] == 4))
print("Что спрашивают на шаге 2 у 2-шаговых:",
      collections.Counter(cell[q["gold"][1]]["rel"] for q in qs if q["type"] == "multihop" and q["hops"] == 2))
