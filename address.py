"""
address.py — адресация ячеек памяти «от грубого к точному» (coarse-to-fine).

Проблема из пилота: при чтении через одну LoRA нужен точный ПЕРВЫЙ результат, а
ячейки одной сущности образуют плотный «кластер» (у всех одно имя), где BM25
путает отношения (top-1 ≈ 66% при Recall@10 ≈ 97%). Поэтому два этапа:

  1. Грубый: найти кластер = сущность.
     EntityLinker — точное совпадение имени (самое длинное), затем нечёткое с
     высоким порогом (опечатки), затем «я/мой/мне» -> персона USER.
     Это аналог кластерного поиска (IVF): сначала выбираем кластер, потом ищем в нём.
  2. Точный: выбрать отношение внутри кластера.
     RelationClassifier — логистическая регрессия на TF-IDF (слова 1-2 + символьные
     n-граммы 2-5) по вопросу, где имена заменены на тип (PERSONENT и т. п.),
     отдельная модель на номер шага цепочки (1, 2, 3+).
     Обучение — на ДРУГИХ мирах и только на видимых (seen) шаблонах, плюс
     видимые вопросы ячеек тестового мира (это данные записи, они доступны).
  3. Слияние рангов классификатора и BM25 внутри кластера через Reciprocal Rank
     Fusion (Cormack et al., 2009): score = sum 1 / (k + rank), k = 60.
"""
import re
from collections import defaultdict
from difflib import SequenceMatcher

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from templates import REL

TYPE_TOK = {"person": "PERSONENT", "team": "TEAMENT", "service": "SERVICEENT", "client": "CLIENTENT"}
FIRST_PERSON = re.compile(r"\b(I|I'm|my|me|myself|mine)\b")
RRF_K = 60


class EntityLinker:
    def __init__(self, world, fuzzy=0.92):
        self.etype = {eid: e["type"] for eid, e in world["entities"].items()}
        self.by_name = {e["name"].lower(): eid for eid, e in world["entities"].items() if e["type"] != "user"}
        self.names = sorted(self.by_name, key=len, reverse=True)       # длинные имена — первыми
        # шаблон «имя как отдельное слово» (дефис считаем частью имени сервиса)
        self.pat = {n: re.compile(r"(?<![\w-])" + re.escape(n) + r"(?![\w-])") for n in self.names}
        self.fuzzy = fuzzy

    def find_all(self, text):
        """Все точные вхождения имён: [(start, end, eid)], без перекрытий."""
        low, out, taken = text.lower(), [], []
        for n in self.names:
            for m in self.pat[n].finditer(low):
                if not any(m.start() < e and s < m.end() for s, e in taken):
                    out.append((m.start(), m.end(), self.by_name[n])); taken.append((m.start(), m.end()))
        return sorted(out)

    def link(self, text):
        """Сущность вопроса: (eid, способ) или (None, None)."""
        m = self.find_all(text)
        if m:
            return m[0][2], "exact"
        # нечёткое совпадение: окно из стольких же слов, сколько в имени
        words = re.findall(r"[\w-]+", text.lower())
        best = (0.0, None)
        for n in self.names:
            k = len(n.split())
            for i in range(len(words) - k + 1):
                r = SequenceMatcher(None, " ".join(words[i:i + k]), n).ratio()
                if r > best[0]:
                    best = (r, self.by_name[n])
        if best[0] >= self.fuzzy:
            return best[1], "fuzzy"
        if FIRST_PERSON.search(text):
            return "USER", "first_person"
        return None, None

    def link_step(self, step):
        """Сущность, выписанная моделью шагом цепочки ('Rudsev', 'team Rudsev', имя)."""
        s = re.sub(r"^team\s+", "", step.strip().lower())
        if s in self.by_name:
            return self.by_name[s]
        m = self.find_all(step)
        return m[0][2] if m else None

    def mask(self, text):
        """Имена -> токены типа: 'Who leads team Kesvar?' -> 'Who leads team TEAMENT?'."""
        out, last = "", 0
        for s, e, eid in self.find_all(text):
            out += text[last:s] + TYPE_TOK[self.etype[eid]]
            last = e
        return out + text[last:]


def _bucket(hop):
    return min(hop, 3)          # шаги 3 и 4 объединены (данных мало)


class RelationClassifier:
    def __init__(self, C=10.0):
        self.C, self.models = C, {}

    def fit(self, rows):
        """rows: (замаскированный вопрос, номер шага, отношение)."""
        by = defaultdict(list)
        for t, h, r in rows:
            by[_bucket(h)].append((t, r))
        for b, data in by.items():
            texts, labels = zip(*data)
            vw = TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)
            vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 5), sublinear_tf=True)
            X = hstack([vw.fit_transform(texts), vc.fit_transform(texts)]).tocsr()
            clf = LogisticRegression(C=self.C, max_iter=3000).fit(X, labels)
            self.models[b] = (vw, vc, clf)
        return self

    def proba(self, masked, hop, allowed):
        """Вероятности отношений из allowed (перенормированы на этот набор)."""
        vw, vc, clf = self.models[_bucket(hop)] if _bucket(hop) in self.models else self.models[1]
        p = clf.predict_proba(hstack([vw.transform([masked]), vc.transform([masked])]).tocsr())[0]
        d = {r: p[i] for i, r in enumerate(clf.classes_)}
        out = {r: d.get(r, 1e-6) for r in allowed}
        z = sum(out.values()) or 1.0
        return {r: v / z for r, v in out.items()}


def training_rows(datasets, test_cells=None, test_linker=None):
    """Обучающие примеры для классификатора отношений (без утечки тестовых шаблонов).
    datasets — миры ДРУГИХ сидов: (world, cells, docs, queries, stats).
    test_cells — ячейки тестового мира: берём только их видимые вопросы и write_steps
    (это данные фазы записи, они существуют до любого теста)."""
    rows = []
    rel_of = {}
    for world, cells, _, qs, _ in datasets:
        lk = EntityLinker(world)
        for c in cells:
            rel_of[c["id"]] = c["rel"]
            for q, _ in c["write_qa"] + c.get("write_steps", []):
                rows.append((lk.mask(q), 1, c["rel"]))
        cid = {c["id"]: c for c in cells}
        for q in qs:
            if q.get("tpl_split") != "seen" or not q["gold"]:
                continue
            for i, g in enumerate(q["gold"]):
                rows.append((lk.mask(q["question"]), i + 1, cid[g]["rel"]))
    if test_cells is not None:
        for c in test_cells:
            for q, _ in c["write_qa"] + c.get("write_steps", []):
                rows.append((test_linker.mask(q), 1, c["rel"]))
    return rows


class HybridAddresser:
    """Кандидаты на чтение: внутри кластера сущности — RRF(классификатор, BM25)."""

    def __init__(self, world, cells, clf, bm25, gate=0.5):
        """gate — порог уверенности классификатора: если p(лучшего отношения) >= gate,
        порядок внутри кластера задаёт классификатор; иначе — RRF(классификатор, BM25).
        (BM25 внутри кластера часто неинформативен: у всех ячеек одно имя, а слова
        косвенных вопросов с текстом ячейки не пересекаются.) Подбирается на dev-мире."""
        self.lk, self.clf, self.bm, self.gate = EntityLinker(world), clf, bm25, gate
        self.cell = {c["id"]: c for c in cells}
        self.by_subj = defaultdict(list)
        for c in cells:
            self.by_subj[c["s"]].append(c["id"])
        self.etype = {eid: e["type"] for eid, e in world["entities"].items()}

    def candidates(self, question, hop=1, step=None, used=()):
        """Возвращает (упорядоченный список ячеек, info)."""
        query = question + (" " + step if step else "")
        bm_rank = [i for i in self.bm.rank(query) if i not in used]
        if hop == 1:
            eid, how = self.lk.link(question)
        else:
            eid, how = self.lk.link_step(step), "step"
        info = {"entity": eid, "how": how, "bm_top": self.bm.top_score(query)}
        if eid is None:
            info["linked"] = False
            return bm_rank, info
        info["linked"] = True
        etype = self.etype[eid]
        allowed = [r for r, sp in REL.items() if sp["subj"] == etype]
        p = self.clf.proba(self.lk.mask(question), hop, allowed)
        cluster = [i for i in self.by_subj[eid] if i not in used]
        present = {self.cell[i]["rel"] for i in self.by_subj[eid]}
        top_rel = max(p, key=p.get)
        info.update(p=p, p_top=p[top_rel], top_rel=top_rel, top_rel_exists=top_rel in present,
                    p_missing=sum(v for r, v in p.items() if r not in present))
        clf_rank = sorted(cluster, key=lambda i: -p[self.cell[i]["rel"]])
        bm_in = [i for i in bm_rank if i in set(cluster)]
        score = defaultdict(float)
        for rank_list in (clf_rank, bm_in):
            for r, i in enumerate(rank_list):
                score[i] += 1.0 / (RRF_K + r + 1)
        if p[top_rel] >= self.gate:
            fused = clf_rank                       # классификатор уверен — его порядок
        else:
            # иначе RRF; при равенстве решает вероятность классификатора
            fused = sorted(cluster, key=lambda i: (-score[i], -p[self.cell[i]["rel"]]))
        info["top_cell"] = clf_rank[0] if clf_rank else None
        # после кластера — остальные ячейки по BM25 (чтобы список был полным для Recall@10)
        return fused + [i for i in bm_rank if i not in set(cluster)], info
