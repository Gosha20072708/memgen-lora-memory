"""
generator.py — пилот генератора датасета для LLM-памяти.

Что делает (по шагам):
  1. build_world()   — строит граф вымышленной компании (+ персона «я»).
                       Имена выдуманы из слогов => фактов нет в претрейне LLM.
  2. make_cells()    — каждое ребро графа = одна ячейка-факт: канонический текст
                       (для RAG/контекста) + перефразировки и QA-пары (для записи
                       в LoRA) + «memory note» (для декодирования содержимого).
  3. make_docs()     — те же факты, собранные в «страницы» сущностей
                       (документный вид для RAG по документам).
  4. make_queries()  — запросы 7 типов с золотыми ячейками и ответом:
        direct, paraphrase, multihop (2-4 шага), bridge_named,
        indirect_persona, multihop_bridge, negative (4 подвида).
  5. фильтры         — короткие пути, утечка ответа, дубли, лексические
                       подсказки (как в InMind: BM25 + TF-IDF не должны находить
                       золотую ячейку по словам вопроса).

Запуск:  python generator.py --seed 7 --out data
"""
import argparse
import json
import os
import random
import re
from collections import Counter, defaultdict

from knowledge import (CITY_UTC, DB_FEATURES, DB_VERSIONS, DISHES, RESTRICTIONS,
                       RESTRICTION_PHRASES_1P, RESTRICTION_PHRASES_3P, RUNTIME_FEATURES,
                       RUNTIME_VERSIONS, dish_verdict, feature_supported, local_time)
from templates import (BRIDGE_NAMED, BRIDGE_PERSONA, N_SEEN_BRIDGE, NP_RELATIONS, REL, UNKNOWN,
                       bridge_split, rel_split)

# ----------------------------------------------------------------------------
# Имена. Слоги подобраны так, чтобы слова не совпадали с английскими и с
# известными брендами. Проверка «модель не знает фактов» всё равно делается
# отдельно (closed-book прогон), это лишь первая линия защиты.
# ----------------------------------------------------------------------------
SYL = ["vel", "mor", "tri", "zan", "kor", "dra", "fen", "sol", "bri", "tav", "nyr", "quo",
       "gal", "rix", "pal", "dor", "vex", "lum", "sar", "ken", "jor", "wyn", "ost", "mal",
       "ery", "fal", "gro", "hal", "ilm", "kes", "lir", "nov", "pyr", "rel", "sev", "tor",
       "ulm", "var", "yel", "zor", "bex", "cyr", "dal", "ems", "fyr", "gil", "jen", "kyl",
       "mav", "orn", "pex", "qir", "rud", "tam", "uvo", "wex", "yor", "zel", "bran", "creo"]
LAST_SUFFIX = ["ov", "ski", "berg", "sen", "ard", "ell", "ane", "ix", "ur", "is"]
SERVICE_SUFFIX = ["api", "gateway", "worker", "ui", "sync", "billing", "auth", "search",
                  "ledger", "notify", "scheduler", "reports"]
CLIENT_SUFFIX = ["Group", "Holdings", "Labs", "Logistics", "Retail", "Bank", "Foods", "Media"]
CHANNEL_SUFFIX = ["dev", "team", "eng", "ops"]
SERVICE_SUFFIX_L = set(SERVICE_SUFFIX)                  # общие суффиксы — не «чужие» части имени
CLIENT_SUFFIX_L = {s.lower() for s in CLIENT_SUFFIX}
ROLES = ["backend engineer", "frontend engineer", "data analyst", "QA engineer", "SRE",
         "product manager", "designer", "ML engineer", "account manager", "DevOps engineer"]


class Namer:
    """Выдаёт уникальные выдуманные имена (не повторяются внутри мира)."""

    def __init__(self, rng, forbidden=()):
        self.rng = rng
        self.used = set(n.lower() for n in forbidden)   # имена других миров тоже нельзя
        # части имён ('bridor' из 'team Bridor', 'velmor' из 'velmor-api'): новое имя не
        # должно случайно содержать чужую часть, иначе «неизвестная» сущность похожа на известную
        self.used_parts = set(p for n in self.used for p in re.split(r"[ -]", n))

    def _stem(self, k=2):
        return "".join(self.rng.choice(SYL) for _ in range(k))

    def _take(self, make, allow=()):
        """Повторяем, пока не получим незанятое имя. allow — части имени, которые
        разрешено переиспользовать (задуманные двойники: общий ствол/имя)."""
        allow = {a.lower() for a in allow}
        for _ in range(10000):
            name = make()
            parts = [p for p in re.split(r"[ -]", name.lower())
                     if p not in allow and p not in SERVICE_SUFFIX_L and p not in CLIENT_SUFFIX_L]
            if name.lower() not in self.used and not any(p in self.used_parts for p in parts):
                self.used.add(name.lower())
                self.used_parts.update(re.split(r"[ -]", name.lower()))
                return name
        raise RuntimeError("names exhausted")

    def person(self, first=None):
        # имя выбираем ВНУТРИ попытки (если оно не задано), иначе неудачное имя
        # повторялось бы во всех попытках
        def make():
            f = first or self._stem(2).capitalize()
            return f"{f} {(self._stem(1) + self.rng.choice(LAST_SUFFIX)).capitalize()}"
        return self._take(make, allow=[first] if first else ())

    def team(self):
        return self._take(lambda: self._stem(2).capitalize())

    def service(self, stem=None, avoid_suffix=None):
        def make():
            st = stem or self._stem(2)
            suf = self.rng.choice([s for s in SERVICE_SUFFIX if s != avoid_suffix])
            return f"{st}-{suf}"
        return self._take(make, allow=[stem] if stem else ())

    def client(self, stem=None, avoid_suffix=None):
        def make():
            st = (stem or self._stem(2)).capitalize()
            suf = self.rng.choice([s for s in CLIENT_SUFFIX if s != avoid_suffix])
            return f"{st} {suf}"
        return self._take(make, allow=[stem] if stem else ())


def time_aliases(a):
    """Для ответов-времени '06:00' допускаем и '6:00'; для остальных — сам ответ."""
    if re.fullmatch(r"\d\d:00", a):
        return [a, a.lstrip("0") or "0:00"]
    return [a]


def cap(s):
    """Заглавная буква в начале предложения. Имена сервисов (с дефисом, вида
    'velmor-api') не трогаем: они всегда пишутся строчными, иначе одно и то же
    имя выглядит в ячейке и в вопросе по-разному."""
    if not s or "-" in s.split(" ")[0]:
        return s
    return s[:1].upper() + s[1:]


# ----------------------------------------------------------------------------
# 1. Граф мира
# ----------------------------------------------------------------------------
def build_world(seed, n_teams=6, members_per_team=4, n_services=14, n_clients=8,
                p_diet=0.4, p_db=0.75, p_dep=0.6, forbidden_names=()):
    """Возвращает dict: entities {id: {type, name}}, facts [(s, rel, o)].

    o — id сущности (если REL[rel]['obj'] не None) или литерал (строка).
    Все отношения функциональные: у подлежащего не больше одного факта на
    отношение => ответы однозначны.
    """
    rng = random.Random(seed)
    nm = Namer(rng, forbidden_names)
    E, F = {}, []

    def add(eid, etype, name):
        E[eid] = {"type": etype, "name": name}

    # --- команды
    teams = []
    for i in range(n_teams):
        tid = f"T{i:02d}"
        add(tid, "team", nm.team())
        teams.append(tid)

    # --- люди: глава инженерии (без команды и менеджера — для негативов),
    #     лиды команд и рядовые сотрудники
    people = []
    head = "P00"
    add(head, "person", nm.person())
    F += [(head, "person.role", "head of engineering")]
    people.append(head)
    leads = {}
    pid = 1
    for t in teams:
        p = f"P{pid:02d}"; pid += 1
        add(p, "person", nm.person())
        F += [(p, "person.team", t), (p, "person.role", "team lead"),
              (p, "person.manager", head), (t, "team.lead", p)]
        leads[t] = p
        people.append(p)
    # пары людей с одинаковым именем = дистракторы для поиска (как переименования в HERB)
    shared_first = [E[leads[teams[0]]]["name"].split()[0], E[leads[teams[1]]]["name"].split()[0]]
    for t in teams:
        for k in range(members_per_team):
            p = f"P{pid:02d}"; pid += 1
            first = shared_first[k % 2] if (k == 0 and t in teams[2:4]) else None
            add(p, "person", nm.person(first=first))
            # менеджер: 40% — лид своей команды, иначе лид другой (матричная структура,
            # чтобы «менеджер X» и «лид команды X» не совпадали всегда)
            mgr = leads[t] if rng.random() < 0.4 else leads[rng.choice([x for x in teams if x != t])]
            F += [(p, "person.team", t), (p, "person.role", rng.choice(ROLES)),
                  (p, "person.manager", mgr)]
            people.append(p)
    cities = list(CITY_UTC)
    for p in people:
        F.append((p, "person.city", rng.choice(cities)))
        if rng.random() < p_diet:
            F.append((p, "person.diet", rng.choice(list(RESTRICTIONS))))
    for t in teams:
        F.append((t, "team.channel", f"#{E[t]['name'].lower()}-{rng.choice(CHANNEL_SUFFIX)}"))

    # --- сервисы (две пары с общим «стволом» имени = сложные дистракторы)
    services = []
    stems = {}
    for i in range(n_services):
        sid = f"S{i:02d}"
        if i in (3, 7):                       # «двойник» сервиса i-1: тот же ствол, другой суффикс
            prev = E[services[-1]]["name"]
            st, suf = prev.split("-", 1)
            add(sid, "service", nm.service(stem=st, avoid_suffix=suf))
        else:
            add(sid, "service", nm.service())
        services.append(sid)
        stems[sid] = E[sid]["name"].split("-")[0]
        F.append((sid, "service.owner", rng.choice(teams)))
        fam = rng.choice(list(RUNTIME_VERSIONS))
        F.append((sid, "service.runtime", f"{fam} {rng.choice(RUNTIME_VERSIONS[fam])}"))
        if rng.random() < p_db:
            dfam = rng.choice(list(DB_VERSIONS))
            F.append((sid, "service.database", f"{dfam} {rng.choice(DB_VERSIONS[dfam])}"))
        if i > 0 and rng.random() < p_dep:     # зависимость только на более ранний сервис => без циклов
            F.append((sid, "service.depends", rng.choice(services[:-1])))

    # --- клиенты
    for i in range(n_clients):
        cid = f"C{i:02d}"
        add(cid, "client", nm.client())
        F += [(cid, "client.manager", rng.choice(people[1:])),
              (cid, "client.service", rng.choice(services))]

    # --- персона «я» (личная память ассистента)
    add("USER", "user", "me")
    home = rng.choice([c for c in cities if CITY_UTC[c] != CITY_UTC["Moscow"]])
    parents = rng.choice([c for c in cities if CITY_UTC[c] not in (CITY_UTC["Moscow"], CITY_UTC[home])])
    F += [("USER", "user.team", rng.choice(teams)),
          ("USER", "user.home_city", home),
          ("USER", "user.parents_city", parents),
          ("USER", "user.python", rng.choice(RUNTIME_VERSIONS["Python"])),
          ("USER", "user.diet", rng.choice(list(RESTRICTIONS)))]
    return {"seed": seed, "entities": E, "facts": F}


# ----------------------------------------------------------------------------
# Вспомогательные функции для отображения сущностей и ответов
# ----------------------------------------------------------------------------
def ref(world, eid):
    """Как сущность называется в тексте: команды — 'team X', остальные — по имени."""
    e = world["entities"][eid]
    return f"team {e['name']}" if e["type"] == "team" else e["name"]


def obj_text(world, rel, o):
    """Текст объекта факта в утверждении."""
    if REL[rel]["obj"] is not None:
        return ref(world, o)
    if rel in ("person.diet", "user.diet"):
        return RESTRICTIONS[o]
    return o


def answer_of(world, rel, o):
    """Канонический ответ + допустимые синонимы для проверки."""
    if REL[rel]["obj"] is not None:
        e = world["entities"][o]
        if e["type"] == "team":
            return e["name"], [e["name"], f"team {e['name']}"]
        return e["name"], [e["name"]]
    if rel in ("person.diet", "user.diet"):
        canon = RESTRICTIONS[o]
        extra = {"tree_nut": ["tree nuts", "allergic to tree nuts"], "peanut": ["peanuts", "allergic to peanuts"],
                 "shellfish": ["shellfish", "allergic to shellfish"], "lactose": ["lactose intolerant", "lactose"],
                 "vegetarian": ["vegetarian diet"], "coeliac": ["coeliac", "gluten", "celiac disease"]}[o]
        return canon, [canon] + extra
    if rel == "user.python":
        return o, [o, f"Python {o}"]
    return o, [o]


# ----------------------------------------------------------------------------
# 2. Ячейки
# ----------------------------------------------------------------------------
def make_cells(world, seed):
    rng = random.Random(seed + 1)
    cells = []
    index = {}       # (s, rel) -> cell id: у каждой пары не больше одного факта
    for i, (s, rel, o) in enumerate(world["facts"]):
        spec = REL[rel]
        ot = obj_text(world, rel, o)
        if rel == "person.diet":
            stmts = [f"{ref(world, s)} {ph}." for ph in RESTRICTION_PHRASES_3P[o]] + \
                    [f"The dietary restriction of {ref(world, s)} is {ot}."]
        elif rel == "user.diet":
            stmts = list(RESTRICTION_PHRASES_1P[o]) + [f"My dietary restriction is {ot}."]
        elif s == "USER":
            stmts = [t.format(o=ot) for t in spec["stmts"]]
        else:
            stmts = [cap(t.format(s=ref(world, s), o=ot)) for t in spec["stmts"]]
        ans, aliases = answer_of(world, rel, o)
        x = ref(world, s) if s != "USER" else ""
        qa = [(cap(q.format(x=x)), ans) for q in spec["q_seen"]]
        canon = stmts[rng.randrange(len(stmts))]     # канонический текст — случайная формулировка
        cid = f"c{i:04d}"
        cells.append({
            "id": cid, "s": s, "rel": rel, "o": o,
            "text": canon,                 # что кладём в контекст RAG / long-context / oracle
            "write_texts": stmts,          # перефразировки для записи в LoRA
            "write_qa": qa,                # QA-пары с «видимыми» шаблонами для записи
            "memory_note": canon,          # что ячейка должна выдать при декодировании
            "answer": ans, "aliases": aliases,
            "persona": s == "USER",
        })
        index[(s, rel)] = cid
    return cells, index


# ----------------------------------------------------------------------------
# 3. Документы (страница на сущность) — для RAG по документам
# ----------------------------------------------------------------------------
def make_docs(world, cells, seed):
    rng = random.Random(seed + 2)
    by_subj = defaultdict(list)
    for c in cells:
        by_subj[c["s"]].append(c)
    docs = []
    for s, cs in by_subj.items():
        rng.shuffle(cs)
        title = "Personal notes" if s == "USER" else f"Profile: {ref(world, s)}"
        # каждая ячейка в документе — в случайной формулировке (не обязательно канонической)
        text = " ".join(rng.choice(c["write_texts"]) for c in cs)
        docs.append({"id": f"d_{s}", "title": title, "text": text, "cell_ids": [c["id"] for c in cs]})
    return docs


# ----------------------------------------------------------------------------
# 4. Запросы
# ----------------------------------------------------------------------------
class QueryMaker:
    def __init__(self, world, cells, index, seed):
        self.w, self.cells, self.index = world, cells, index
        self.cell_by_id = {c["id"]: c for c in cells}
        self.rng = random.Random(seed + 3)
        self.queries = []
        # быстрые словари: fact[(s, rel)] = o
        self.fact = {(s, r): o for s, r, o in world["facts"]}
        self.ents_by_type = defaultdict(list)
        for eid, e in world["entities"].items():
            self.ents_by_type[e["type"]].append(eid)

    def add(self, qtype, subtype, question, answer, aliases, gold, hops, **meta):
        if qtype == "negative":
            meta.setdefault("tpl_split", getattr(self, "_last_split", "seen"))
        self.queries.append({"type": qtype, "subtype": subtype, "question": question,
                             "answer": answer, "aliases": aliases, "gold": gold,
                             "hops": hops, **meta})

    # ---------- прямые и перефразированные ----------
    def direct_and_paraphrase(self, n):
        # одна и та же выборка ячеек для обоих типов => парное сравнение
        pool = [c for c in self.cells]
        self.rng.shuffle(pool)
        for c in pool[:n]:
            spec = REL[c["rel"]]
            x = ref(self.w, c["s"]) if c["s"] != "USER" else ""
            qd = cap(self.rng.choice(spec["q_seen"]).format(x=x))
            qp = cap(self.rng.choice(spec["q_held"]).format(x=x))
            self.add("direct", c["rel"], qd, c["answer"], c["aliases"], [c["id"]], 1, tpl_split="seen")
            self.add("paraphrase", c["rel"], qp, c["answer"], c["aliases"], [c["id"]], 1, tpl_split="held")

    # ---------- цепочки ----------
    def _walk(self, start, n_np):
        """Случайный путь из n_np функциональных отношений «сущность->сущность».
        Возвращает список (rel, from, to) или None, если путь не сложился."""
        path, cur, seen = [], start, {start}
        for _ in range(n_np):
            etype = self.w["entities"][cur]["type"]
            opts = [r for r in NP_RELATIONS if REL[r]["subj"] == etype and (cur, r) in self.fact]
            if not opts:
                return None
            r = self.rng.choice(opts)
            nxt = self.fact[(cur, r)]
            if nxt in seen:                    # не допускаем циклов (A -> B -> A)
                return None
            path.append((r, cur, nxt)); seen.add(nxt); cur = nxt
        return path

    def _np(self, start, path):
        """Именная группа для конца пути: 'the lead of the team that owns X'."""
        x = ref(self.w, start) if start != "USER" else None
        for r, _, _ in path:
            x = REL[r]["np"] if r == "user.team" else REL[r]["np"].format(x=x)
        return x

    def _shortcut(self, chain_ents, final_rel=None, final_obj=None):
        """True, если в цепочке есть короткий путь: прямой факт между сущностями,
        которые должны соединяться только через промежуточные шаги, или у ранней
        сущности то же значение конечного атрибута (ответ угадывается по ней)."""
        ents = set(chain_ents)
        for s, r, o in self.w["facts"]:
            if s in ents and o in ents:
                i, j = chain_ents.index(s), chain_ents.index(o)
                if abs(i - j) >= 2:
                    return True
        if final_rel is not None and REL[final_rel]["obj"] is None:
            for e in chain_ents[:-1]:
                if self.fact.get((e, final_rel)) == final_obj:
                    return True
        return False

    def multihop(self, n_by_hops, max_answer_share=0.08):
        ans_count = Counter()
        total = sum(n_by_hops.values())
        for hops, n in n_by_hops.items():
            made, tries = 0, 0
            while made < n and tries < 20000:
                tries += 1
                start = self.rng.choice(list(self.w["entities"]))
                path = self._walk(start, hops - 1)
                if not path:
                    continue
                if start == "USER" and path[0][0] != "user.team":
                    continue
                end = path[-1][2]
                etype = self.w["entities"][end]["type"]
                # роль не берём финальным звеном: ответы 'team lead'/'head of engineering'
                # угадываются без памяти (в пилоте 7 из 120 цепочек решались так)
                finals = [r for r in REL if REL[r]["subj"] == etype and (end, r) in self.fact
                          and r != "person.role"]
                if not finals:
                    continue
                fr = self.rng.choice(finals)
                fo = self.fact[(end, fr)]
                chain = [start] + [p[2] for p in path]
                if REL[fr]["obj"] is not None and fo in chain:
                    continue
                ents_for_check = chain + ([fo] if REL[fr]["obj"] is not None else [])
                if self._shortcut(ents_for_check, fr, fo):
                    continue
                x = self._np(start, path)
                tpl = self.rng.choice(REL[fr]["q_seen"] + REL[fr]["q_held"])
                q = cap(tpl.format(x=x))
                gold = [self.index[(a, r)] for r, a, _ in path] + [self.index[(end, fr)]]
                ans, al = answer_of(self.w, fr, fo)
                if any(q == qq["question"] for qq in self.queries):
                    continue
                # не даём одному ответу занять больше max_answer_share всех цепочек
                if ans_count[ans] + 1 > max(2, int(max_answer_share * total)):
                    continue
                ans_count[ans] += 1
                self.add("multihop", f"{hops}hop", q, ans, al, gold, hops, chain=chain + [fo],
                         tpl_split=rel_split(fr, tpl))
                made += 1

    # ---------- косвенные (мостик через знания о мире) ----------
    def _bridge_question(self, end, kind, x, templates):
        """Возвращает (question, answer, attr_cell, bridge_info) или None."""
        rng = self.rng
        if kind == "diet":
            tag = self.fact.get((end, "person.diet"))
            if tag is None:
                return None
            # балансируем yes/no: сначала выбираем желаемый ответ, потом блюдо
            want = rng.choice(["yes", "no"])
            dishes = [d for d in DISHES if dish_verdict(d, [tag]) == want]
            if not dishes:
                return None
            d = rng.choice(dishes)
            tpl = rng.choice(templates)
            return (cap(tpl.format(x=x, dish=d)), want,
                    self.index[(end, "person.diet")], {"dish": d, "restriction": tag,
                                                        "tpl_split": bridge_split(templates, tpl)})
        if kind == "tz":
            city = self.fact.get((end, "person.city"))
            if city is None or CITY_UTC[city] == CITY_UTC["Moscow"]:
                return None    # при нулевой разнице ответ = час из вопроса (утечка) — не берём
            h = rng.randint(8, 20)
            tpl = rng.choice(templates)
            return (cap(tpl.format(x=x, h=h)), local_time(h, city),
                    self.index[(end, "person.city")], {"hour_msk": h, "city": city,
                                                        "tpl_split": bridge_split(templates, tpl)})
        if kind in ("runtime", "database"):
            rel = f"service.{kind}"
            val = self.fact.get((end, rel))
            if val is None:
                return None
            fam, ver = val.rsplit(" ", 1)
            feats = (RUNTIME_FEATURES if kind == "runtime" else DB_FEATURES)[fam]
            want = rng.choice(["yes", "no"])
            cand = [f for f, mv in feats.items() if feature_supported(ver, mv) == want]
            if not cand:
                return None
            f = rng.choice(cand)
            tpl = rng.choice(templates)
            return (cap(tpl.format(x=x, feature=f)), want,
                    self.index[(end, rel)], {"feature": f, "value": val,
                                             "tpl_split": bridge_split(templates, tpl)})
        raise ValueError(kind)

    def bridge_named(self, n_by_kind):
        for kind, n in n_by_kind.items():
            etype = "person" if kind in ("diet", "tz") else "service"
            made, tries = 0, 0
            while made < n and tries < 5000:
                tries += 1
                e = self.rng.choice(self.ents_by_type[etype])
                r = self._bridge_question(e, kind, ref(self.w, e), BRIDGE_NAMED[kind])
                if r and not any(r[0] == q["question"] for q in self.queries):
                    q, a, cell, info = r
                    self.add("bridge_named", kind, q, a, time_aliases(a), [cell], 1, bridge=info,
                             tpl_split=info.pop("tpl_split"))
                    made += 1

    def multihop_bridge(self, n):
        kinds = ["diet", "tz", "runtime", "database"]
        quota = {k: n // len(kinds) + (1 if i < n % len(kinds) else 0) for i, k in enumerate(kinds)}
        made, tries = 0, 0
        while made < n and tries < 50000:
            tries += 1
            open_kinds = [k for k in kinds if quota[k] > 0]
            if not open_kinds:
                break
            kind = self.rng.choice(open_kinds)
            target = "person" if kind in ("diet", "tz") else "service"
            start = self.rng.choice(list(self.w["entities"]))
            path = self._walk(start, self.rng.choice([1, 2]))
            if not path or self.w["entities"][path[-1][2]]["type"] != target:
                continue
            if start == "USER" and path[0][0] != "user.team":
                continue
            end = path[-1][2]
            chain = [start] + [p[2] for p in path]
            if self._shortcut(chain):
                continue
            r = self._bridge_question(end, kind, self._np(start, path), BRIDGE_NAMED[kind])
            if not r or any(r[0] == q["question"] for q in self.queries):
                continue
            q, a, cell, info = r
            gold = [self.index[(a_, r_)] for r_, a_, _ in path] + [cell]
            self.add("multihop_bridge", kind, q, a, time_aliases(a), gold, len(gold), bridge=info, chain=chain,
                     tpl_split=info.pop("tpl_split"))
            quota[kind] -= 1
            made += 1

    def indirect_persona(self, n_by_kind):
        rng = self.rng
        for kind, n in n_by_kind.items():
            made, tries = 0, 0
            while made < n and tries < 3000:
                tries += 1
                tpl = rng.choice(BRIDGE_PERSONA[kind])
                if kind == "diet":
                    tag = self.fact[("USER", "user.diet")]
                    want = rng.choice(["yes", "no"])
                    ds = [d for d in DISHES if dish_verdict(d, [tag]) == want]
                    if not ds:
                        continue
                    d = rng.choice(ds)
                    q, a, cell, info = tpl.format(dish=d), want, self.index[("USER", "user.diet")], {"dish": d, "restriction": tag}
                elif kind in ("home_tz", "parents_tz"):
                    rel = "user.home_city" if kind == "home_tz" else "user.parents_city"
                    city = self.fact[("USER", rel)]
                    h = rng.randint(8, 20)
                    q, a, cell, info = tpl.format(h=h), local_time(h, city), self.index[("USER", rel)], {"hour_msk": h, "city": city}
                else:  # python
                    ver = self.fact[("USER", "user.python")]
                    want = rng.choice(["yes", "no"])
                    cand = [f for f, mv in RUNTIME_FEATURES["Python"].items() if feature_supported(ver, mv) == want]
                    if not cand:
                        continue
                    f = rng.choice(cand)
                    q, a, cell, info = tpl.format(feature=f), want, self.index[("USER", "user.python")], {"feature": f, "value": f"Python {ver}"}
                if any(q == qq["question"] for qq in self.queries):
                    continue
                self.add("indirect_persona", kind, q, a, time_aliases(a), [cell], 1, bridge=info,
                         tpl_split=bridge_split(BRIDGE_PERSONA[kind], tpl))
                made += 1

    # ---------- негативные ----------
    def negatives(self, n_each):
        rng, w = self.rng, self.w
        nm = Namer(rng, [e["name"] for e in w["entities"].values()])
        by_type_rels = defaultdict(list)
        for r, spec in REL.items():
            if spec["subj"] != "user":
                by_type_rels[spec["subj"]].append(r)

        def q_for(rel, x):
            spec = REL[rel]
            tpl = rng.choice(spec["q_seen"] + spec["q_held"])
            self._last_split = rel_split(rel, tpl)
            return cap(tpl.format(x=x))

        # (a) неизвестная сущность — имени нет в памяти
        for _ in range(n_each):
            et = rng.choice(["person", "team", "service", "client"])
            name = {"person": nm.person, "team": nm.team, "service": nm.service, "client": nm.client}[et]()
            x = f"team {name}" if et == "team" else name
            self.add("negative", "unknown_entity", q_for(rng.choice(by_type_rels[et]), x),
                     UNKNOWN, [UNKNOWN], [], 0, fake_name=name)
        # (b) почти совпадающее имя: у существующей сущности меняем суффикс/фамилию
        for _ in range(n_each):
            et = rng.choice(["person", "service", "client"])
            src = rng.choice(self.ents_by_type[et])
            nm_src = w["entities"][src]["name"]
            if et == "person":
                name = nm.person(first=nm_src.split()[0])
            elif et == "service":
                st, suf = nm_src.split("-", 1)
                name = nm.service(stem=st, avoid_suffix=suf)
            else:
                st, suf = nm_src.split(" ", 1)
                name = nm.client(stem=st, avoid_suffix=suf)
            rels = [r for r in by_type_rels[et] if (src, r) in self.fact]
            distract = [self.index[(src, r)] for r in rels]
            self.add("negative", "near_miss", q_for(rng.choice(rels), name), UNKNOWN, [UNKNOWN],
                     [], 0, distractors=distract, near_of=src, fake_name=name)
        # (c) сущность есть, а нужного факта нет
        missing = [(e, r) for et in ("person", "service", "team", "client") for e in self.ents_by_type[et]
                   for r in by_type_rels[et] if (e, r) not in self.fact]
        rng.shuffle(missing)
        for e, r in missing[:n_each]:
            distract = [self.index[(e, rr)] for rr in by_type_rels[w["entities"][e]["type"]] if (e, rr) in self.fact]
            self.add("negative", "missing_attr", q_for(r, ref(w, e)), UNKNOWN, [UNKNOWN], [], 0,
                     distractors=distract, missing=[e, r])
        # (d) оборванная цепочка: на каком-то шаге нужного факта нет
        made, tries = 0, 0
        while made < n_each and tries < 5000:
            tries += 1
            e, r = rng.choice(missing)
            if REL[r]["np"] is None:
                continue
            # (e, r) отсутствует -> «the X of e» не существует; добавим ещё один шаг сверху
            x = REL[r]["np"].format(x=ref(w, e))
            obj_type = REL[r]["obj"]
            final = rng.choice(by_type_rels[obj_type])
            q = q_for(final, x)
            if any(q == qq["question"] for qq in self.queries):
                continue
            self.add("negative", "broken_chain", q, UNKNOWN, [UNKNOWN], [], 0, missing=[e, r])
            made += 1


# ----------------------------------------------------------------------------
# 4b. Данные для ЗАПИСИ ячейки (фаза «dreaming»), кроме утверждений и видимых QA
# ----------------------------------------------------------------------------
BRIDGE_KIND_OF = {"person.diet": ("named", "diet"), "person.city": ("named", "tz"),
                  "service.runtime": ("named", "runtime"), "service.database": ("named", "database"),
                  "user.diet": ("persona", "diet"), "user.home_city": ("persona", "home_tz"),
                  "user.parents_city": ("persona", "parents_tz"), "user.python": ("persona", "python")}


def _bridge_text(world, fact, rel, s, tpl, rng):
    """Заполняет шаблон мостика случайным блюдом/часом/фичей. Возвращает (вопрос, значение-шаг)."""
    o = fact[(s, rel)]
    x = ref(world, s) if s != "USER" else ""
    if rel in ("person.diet", "user.diet"):
        return cap(tpl.format(x=x, dish=rng.choice(list(DISHES)))), RESTRICTIONS[o]
    if rel in ("person.city", "user.home_city", "user.parents_city"):
        return cap(tpl.format(x=x, h=rng.randint(8, 20))), o
    if rel == "user.python":
        return tpl.format(feature=rng.choice(list(RUNTIME_FEATURES["Python"]))), f"Python {o}"
    fam = o.rsplit(" ", 1)[0]
    feats = (RUNTIME_FEATURES if rel == "service.runtime" else DB_FEATURES)[fam]
    return cap(tpl.format(x=x, feature=rng.choice(list(feats)))), o


def make_write_aug(world, cells, queries, seed):
    """Добавляет каждой ячейке:
      write_neg   — «посторонние» вопросы с ответом 'unknown': на них LoRA этой ячейки
                    НЕ должна отвечать своим фактом (иначе включённая ячейка «перебивает»
                    любой вопрос и даёт ложные срабатывания). Три вида:
                    (a) похожее выдуманное имя + то же отношение (near-miss);
                    (b) та же сущность, другое отношение / другой мостик;
                    (c) другая существующая сущность того же типа + то же отношение.
      write_steps — вопросы-мостики и вложенные цепочки, где ячейка — первый шаг:
                    цель 'Steps: <значение>' (без ответа), чтобы модель под этой LoRA
                    выписывала факт шагом рассуждения, а не выдавала его вместо ответа.
    Используются ТОЛЬКО видимые (seen) шаблоны. Отдельный генератор случайных чисел —
    ячейки и запросы от этого не меняются."""
    rng = random.Random(seed + 11)
    fact = {(s_, r_): o_ for s_, r_, o_ in world["facts"]}
    fake = [q["fake_name"] for q in queries if q.get("fake_name")]
    nm = Namer(rng, [e["name"] for e in world["entities"].values()] + fake)
    test_q = {q["question"] for q in queries}
    by_type = defaultdict(list)
    for eid, e in world["entities"].items():
        by_type[e["type"]].append(eid)
    rels_of_type = defaultdict(list)
    for r, spec in REL.items():
        rels_of_type[spec["subj"]].append(r)

    def seen_q(rel, x):
        return cap(rng.choice(REL[rel]["q_seen"]).format(x=x))

    for c in cells:
        s, rel = c["s"], c["rel"]
        etype = world["entities"][s]["type"]
        x = ref(world, s) if s != "USER" else ""
        neg = []
        # (a) похожее имя
        if etype in ("person", "service", "client"):
            nm_src = world["entities"][s]["name"]
            try:   # одно похожее имя на ячейку; у ствола сервиса вариантов мало — может кончиться
                if etype == "person":
                    name = nm.person(first=nm_src.split()[0])
                elif etype == "service":
                    st, suf = nm_src.split("-", 1)
                    name = nm.service(stem=st, avoid_suffix=suf)
                else:
                    st, suf = nm_src.split(" ", 1)
                    name = nm.client(stem=st, avoid_suffix=suf)
                neg.append(seen_q(rel, name))
            except RuntimeError:
                pass
        elif etype == "team":
            neg.append(seen_q(rel, f"team {nm.team()}"))
        # (b) та же сущность, другие отношения и другие мостики
        others = [r for r in rels_of_type[etype] if r != rel]
        for r in rng.sample(others, min(3, len(others))):
            neg.append(seen_q(r, x))
        for r2, (fam, kind) in BRIDGE_KIND_OF.items():
            if REL[r2]["subj"] == etype and r2 != rel and (s, r2) in fact:
                tpls = (BRIDGE_NAMED if fam == "named" else BRIDGE_PERSONA)[kind][:N_SEEN_BRIDGE]
                neg.append(_bridge_text(world, fact, r2, s, rng.choice(tpls), rng)[0])
        # (c) другая сущность того же типа, то же отношение
        if etype != "user":
            for e2 in rng.sample([e for e in by_type[etype] if e != s], 2):
                neg.append(seen_q(rel, ref(world, e2)))
        own = {q for q, _ in c["write_qa"]}
        c["write_neg"] = [(q, UNKNOWN) for q in dict.fromkeys(neg) if q not in own and q not in test_q]

        steps = []
        if rel in BRIDGE_KIND_OF:
            fam, kind = BRIDGE_KIND_OF[rel]
            tpls = (BRIDGE_NAMED if fam == "named" else BRIDGE_PERSONA)[kind][:N_SEEN_BRIDGE]
            for t in tpls:
                steps.append(_bridge_text(world, fact, rel, s, t, rng))
        if REL[rel]["np"] is not None:
            obj_type = REL[rel]["obj"]
            np_x = REL[rel]["np"] if rel == "user.team" else REL[rel]["np"].format(x=x)
            finals = [r for r in rels_of_type[obj_type] if r != "person.role"]
            for fr in rng.sample(finals, min(2, len(finals))):
                steps.append((seen_q(fr, np_x), c["answer"]))
        c["write_steps"] = [(q, f"Steps: {v}") for q, v in steps if q not in test_q]
    return cells


# ----------------------------------------------------------------------------
# 5. Фильтры
# ----------------------------------------------------------------------------
def tokenize(text):
    """Простая токенизация для BM25/TF-IDF: слова в нижнем регистре без стоп-слов."""
    stop = {"the", "a", "an", "is", "of", "in", "to", "for", "on", "and", "at", "it", "be",
            "i", "my", "me", "do", "does", "what", "which", "who", "can", "that", "this", "will",
            "would", "are", "am", "with", "by", "its", "their", "where", "when", "there", "any",
            "how", "about", "from", "as", "or", "if", "s"}
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in stop]


def lexical_ranks(cells, questions):
    """Ранги всех ячеек для каждого вопроса под BM25 и TF-IDF (косинус).
    Возвращает два списка словарей {cell_id: rank}, rank с 1."""
    from rank_bm25 import BM25Okapi
    from sklearn.feature_extraction.text import TfidfVectorizer
    from sklearn.metrics.pairwise import cosine_similarity
    import numpy as np
    docs = [tokenize(c["text"]) for c in cells]
    bm25 = BM25Okapi(docs)
    vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
    M = vec.fit_transform([c["text"] for c in cells])
    out_bm, out_tf = [], []
    tie = np.random.default_rng(0).random(len(cells))   # фиксированный случайный порядок для ничьих
    for q in questions:
        s_bm = bm25.get_scores(tokenize(q))
        s_tf = cosine_similarity(vec.transform([q]), M)[0]
        for s, out in ((s_bm, out_bm), (s_tf, out_tf)):
            order = np.lexsort((tie, -s))                  # сначала по score, при равенстве — случайно
            out.append({cells[i]["id"]: r + 1 for r, i in enumerate(order)})
    return out_bm, out_tf


def leakage(q):
    """Ответ дословно встречается в вопросе (кроме yes/no/unknown)."""
    a = q["answer"]
    if a in ("yes", "no", UNKNOWN):
        return False
    return re.search(r"\b" + re.escape(a.lower()) + r"\b", q["question"].lower()) is not None


def build_dataset(seed=7, sizes=None, cue_k=10, forbidden_names=(), cue_filter=True):
    """Собирает мир, ячейки, документы и запросы в памяти (без записи на диск)."""
    sizes = sizes or {}
    world = build_world(seed, forbidden_names=forbidden_names)
    cells, index = make_cells(world, seed)
    docs = make_docs(world, cells, seed)
    qm = QueryMaker(world, cells, index, seed)
    qm.direct_and_paraphrase(sizes.get("direct", 90))
    qm.multihop(sizes.get("multihop", {2: 50, 3: 40, 4: 30}))
    qm.bridge_named(sizes.get("bridge_named", {"diet": 25, "tz": 25, "runtime": 20, "database": 15}))
    qm.indirect_persona(sizes.get("indirect_persona", {"diet": 25, "home_tz": 20, "parents_tz": 20, "python": 20}))
    qm.multihop_bridge(sizes.get("multihop_bridge", 30))
    qm.negatives(sizes.get("negative_each", 25))
    qs = qm.queries

    stats = {"generated": Counter(q["type"] for q in qs)}
    # --- фильтр утечки ответа и дублей
    seen, kept = set(), []
    dropped = Counter()
    for q in qs:
        if leakage(q):
            dropped["leakage"] += 1; continue
        if q["question"] in seen:
            dropped["duplicate"] += 1; continue
        seen.add(q["question"]); kept.append(q)
    qs = kept
    # --- фильтр лексических подсказок для персональных косвенных запросов
    #     (как в InMind: если BM25 или TF-IDF и так находят золотую ячейку в top-k,
    #      это проверка поиска, а не ассоциации — такой вопрос выкидываем)
    ind = [q for q in qs if q["type"] == "indirect_persona"] if cue_filter else []
    rb, rt = lexical_ranks(cells, [q["question"] for q in ind]) if ind else ([], [])
    bad = set()
    for q, a, b in zip(ind, rb, rt):
        r1, r2 = min(a[g] for g in q["gold"]), min(b[g] for g in q["gold"])
        q["gold_rank_bm25"], q["gold_rank_tfidf"] = r1, r2
        if r1 <= cue_k or r2 <= cue_k:
            bad.add(id(q))
    dropped["lexical_cue"] = len(bad)
    qs = [q for q in qs if id(q) not in bad]
    for i, q in enumerate(qs):
        q["id"] = f"q{i:04d}"
    make_write_aug(world, cells, qs, seed)          # данные для записи — после запросов
    stats["kept"] = Counter(q["type"] for q in qs)
    stats["dropped"] = dropped
    return world, cells, docs, qs, stats


def generate(seed=7, out="data", sizes=None, cue_k=10, forbidden_names=()):
    """Собирает датасет и пишет его в папку out."""
    world, cells, docs, qs, stats = build_dataset(seed, sizes, cue_k, forbidden_names)
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "world.json"), "w") as f:
        json.dump(world, f, indent=1, ensure_ascii=False)
    for name, rows in (("cells", cells), ("docs", docs), ("queries", qs)):
        with open(os.path.join(out, f"{name}.jsonl"), "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(os.path.join(out, "gen_stats.json"), "w") as f:
        json.dump({k: dict(v) for k, v in stats.items()}, f, indent=1)
    return world, cells, docs, qs, stats


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default="data")
    args = ap.parse_args()
    _, cells, docs, qs, stats = generate(args.seed, args.out)
    print("cells:", len(cells), "docs:", len(docs), "queries:", len(qs))
    for k, v in stats.items():
        print(k, dict(v))
