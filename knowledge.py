"""
knowledge.py — «знания о мире», которые нужны для косвенных (bridge) запросов.

Зачем это отдельно:
  Косвенный запрос = факт из памяти + знание, которое у LLM уже есть в весах.
  Пример: в памяти «я не переношу лактозу», вопрос «можно ли мне тирамису?».
  Чтобы ответ был проверяемым, мостик берётся из таблицы ниже, а не из головы
  генератора. Все факты реальные и стабильные (не меняются со временем),
  поэтому настоящая LLM (Qwen и т. п.) их знает, а мы можем однозначно
  посчитать правильный ответ.

Правило консервативности: если пара (блюдо, ограничение) спорная (рецепты
отличаются), мы её НЕ используем. Для каждой пары хранится одно из трёх:
  "bad"  — классический рецепт точно нарушает ограничение;
  "ok"   — точно не нарушает;
  нет ключа — спорно, такие вопросы генератор не задаёт.
"""

# ---------------------------------------------------------------------------
# 1. Пищевые ограничения
# ---------------------------------------------------------------------------

# Канонические названия ограничений (это и есть «ответ» на прямой вопрос
# «какое у X пищевое ограничение?»). Ключ — внутренний тег.
RESTRICTIONS = {
    "tree_nut": "tree nut allergy",
    "peanut": "peanut allergy",
    "shellfish": "shellfish allergy",
    "lactose": "lactose intolerance",
    "vegetarian": "vegetarian",
    "coeliac": "coeliac disease",
}

# Как ограничение звучит в тексте ячейки про сотрудника (3-е лицо).
# Несколько вариантов = перефразировки для записи в память.
RESTRICTION_PHRASES_3P = {
    "tree_nut": ["is allergic to tree nuts", "has a tree nut allergy",
                 "cannot eat tree nuts because of an allergy"],
    "peanut": ["is allergic to peanuts", "has a peanut allergy",
               "cannot eat peanuts because of an allergy"],
    "shellfish": ["is allergic to shellfish", "has a shellfish allergy",
                  "cannot eat shellfish because of an allergy"],
    "lactose": ["is lactose intolerant", "has lactose intolerance",
                "cannot digest lactose"],
    "vegetarian": ["is vegetarian", "follows a vegetarian diet",
                   "does not eat meat or fish"],
    "coeliac": ["has coeliac disease", "has coeliac disease and must avoid gluten",
                "must avoid gluten because of coeliac disease"],
}

# То же от первого лица — для персоны («я»), это личная память ассистента.
RESTRICTION_PHRASES_1P = {
    "tree_nut": ["I am allergic to tree nuts.", "I have a tree nut allergy."],
    "peanut": ["I am allergic to peanuts.", "I have a peanut allergy."],
    "shellfish": ["I am allergic to shellfish.", "I have a shellfish allergy."],
    "lactose": ["I am lactose intolerant.", "I can't digest lactose."],
    "vegetarian": ["I am vegetarian.", "I follow a vegetarian diet."],
    "coeliac": ["I have coeliac disease.", "I must avoid gluten because of coeliac disease."],
}

# Блюдо -> {ограничение: "bad"/"ok"}. Отсутствующий ключ = спорно, не спрашиваем.
# Комментарий справа — почему (ингредиент классического рецепта).
DISHES = {
    "macarons":            {"tree_nut": "bad", "peanut": "ok", "shellfish": "ok", "vegetarian": "ok", "coeliac": "ok"},          # миндальная мука
    "baklava":             {"tree_nut": "bad", "coeliac": "bad", "shellfish": "ok", "vegetarian": "ok"},                          # грецкий орех/фисташки, тесто фило
    "marzipan":            {"tree_nut": "bad", "peanut": "ok", "shellfish": "ok", "lactose": "ok", "vegetarian": "ok", "coeliac": "ok"},  # миндаль
    "walnut brownies":     {"tree_nut": "bad", "coeliac": "bad", "shellfish": "ok", "vegetarian": "ok"},                          # грецкий орех, пшеничная мука
    "chicken satay":       {"peanut": "bad", "vegetarian": "bad", "shellfish": "ok", "lactose": "ok"},                            # арахисовый соус, курица
    "pad thai":            {"peanut": "bad", "vegetarian": "bad", "lactose": "ok"},                                               # арахис, рыбный соус/креветки
    "peanut butter cookies": {"peanut": "bad", "coeliac": "bad", "shellfish": "ok", "vegetarian": "ok"},                         # арахисовая паста, мука
    "seafood paella":      {"shellfish": "bad", "vegetarian": "bad", "peanut": "ok", "tree_nut": "ok", "lactose": "ok", "coeliac": "ok"},  # креветки, мидии
    "shrimp tempura":      {"shellfish": "bad", "coeliac": "bad", "vegetarian": "bad", "lactose": "ok"},                          # креветки, кляр на пшенице
    "lobster bisque":      {"shellfish": "bad", "lactose": "bad", "vegetarian": "bad", "peanut": "ok", "tree_nut": "ok"},         # лобстер, сливки
    "tiramisu":            {"lactose": "bad", "coeliac": "bad", "peanut": "ok", "shellfish": "ok", "vegetarian": "ok"},           # маскарпоне, савоярди
    "fettuccine alfredo":  {"lactose": "bad", "coeliac": "bad", "peanut": "ok", "tree_nut": "ok", "shellfish": "ok"},             # сливки/пармезан, паста
    "new york cheesecake": {"lactose": "bad", "coeliac": "bad", "shellfish": "ok", "vegetarian": "ok"},                           # сливочный сыр, корж из печенья
    "beef bourguignon":    {"vegetarian": "bad", "peanut": "ok", "tree_nut": "ok", "shellfish": "ok"},                            # говядина
    "chicken tikka masala": {"vegetarian": "bad", "lactose": "bad", "shellfish": "ok"},                                           # курица, йогурт/сливки
    "spaghetti carbonara": {"vegetarian": "bad", "coeliac": "bad", "shellfish": "ok", "peanut": "ok", "tree_nut": "ok"},          # гуанчиале, паста
    "tonkotsu ramen":      {"vegetarian": "bad", "coeliac": "bad", "tree_nut": "ok", "lactose": "ok"},                            # свиной бульон, пшеничная лапша
    "margherita pizza":    {"lactose": "bad", "coeliac": "bad", "peanut": "ok", "tree_nut": "ok", "shellfish": "ok", "vegetarian": "ok"},  # моцарелла, тесто
    "croissant":           {"coeliac": "bad", "peanut": "ok", "tree_nut": "ok", "shellfish": "ok", "vegetarian": "ok"},           # пшеничная мука
    "salmon nigiri":       {"vegetarian": "bad", "peanut": "ok", "tree_nut": "ok", "lactose": "ok", "shellfish": "ok"},           # лосось (рыба, не моллюски)
    "guacamole":           {"tree_nut": "ok", "peanut": "ok", "shellfish": "ok", "lactose": "ok", "vegetarian": "ok", "coeliac": "ok"},
    "hummus":              {"tree_nut": "ok", "peanut": "ok", "shellfish": "ok", "lactose": "ok", "vegetarian": "ok", "coeliac": "ok"},
    "falafel":             {"tree_nut": "ok", "peanut": "ok", "shellfish": "ok", "lactose": "ok", "vegetarian": "ok"},
}


def dish_verdict(dish, restrictions):
    """Безопасно ли блюдо при наборе ограничений.

    Возвращает "yes" (безопасно), "no" (нарушает хотя бы одно) или None (спорно —
    по какому-то из ограничений нет однозначной метки, такой вопрос не задаём).
    """
    table = DISHES[dish]
    labels = [table.get(r) for r in restrictions]
    if any(l is None for l in labels):
        return None          # хотя бы одна пара спорная -> вопрос не генерируем
    return "no" if "bad" in labels else "yes"


# ---------------------------------------------------------------------------
# 2. Часовые пояса (только города БЕЗ перехода на летнее время,
#    чтобы ответ не зависел от даты; Алматы и Волгоград не берём — у них
#    недавно менялся пояс)
# ---------------------------------------------------------------------------
CITY_UTC = {
    "Moscow": 3, "Kaliningrad": 2, "Samara": 4, "Yekaterinburg": 5, "Omsk": 6,
    "Novosibirsk": 7, "Krasnoyarsk": 7, "Irkutsk": 8, "Vladivostok": 10,
    "Minsk": 3, "Istanbul": 3, "Tbilisi": 4, "Yerevan": 4, "Baku": 4, "Dubai": 4,
    "Tashkent": 5, "Bishkek": 6, "Bangkok": 7, "Singapore": 8, "Shanghai": 8,
    "Tokyo": 9, "Seoul": 9, "Brisbane": 10, "Buenos Aires": -3, "Reykjavik": 0,
}
REFERENCE_CITY = "Moscow"   # время в вопросах всегда задаётся по Москве


def local_time(hour_msk, city):
    """Сколько будет на часах в city, когда в Москве hour_msk:00. Ответ 'HH:00'."""
    h = (hour_msk + CITY_UTC[city] - CITY_UTC[REFERENCE_CITY]) % 24
    return f"{h:02d}:00"


# ---------------------------------------------------------------------------
# 3. Технологии: с какой версии рантайма/СУБД появилась возможность
# ---------------------------------------------------------------------------
# runtime family -> список версий, которые могут встретиться у сервисов
RUNTIME_VERSIONS = {
    "Python": ["3.7", "3.8", "3.9", "3.10", "3.11", "3.12"],
    "Java": ["8", "11", "17", "21"],
    "Node.js": ["12", "14", "16", "18", "20"],
    "Go": ["1.16", "1.17", "1.19", "1.20", "1.21", "1.22"],
}
# (family, feature) -> минимальная версия, где фича есть (официальные релизы)
RUNTIME_FEATURES = {
    "Python": {"structural pattern matching (match/case)": "3.10",
               "the walrus operator (:=)": "3.8",
               "the zoneinfo module": "3.9",
               "the dict union operator (|)": "3.9",
               "the tomllib module": "3.11",
               "exception groups (except*)": "3.11",
               "the PEP 695 type parameter syntax": "3.12"},
    "Java": {"local variable type inference (var)": "10",
             "switch expressions": "14",
             "text blocks": "15",
             "records": "16",
             "sealed classes": "17",
             "virtual threads": "21"},
    "Node.js": {"optional chaining (?.)": "14",
                "the nullish coalescing operator (??)": "14",
                "structuredClone": "17",
                "the global fetch API": "18",
                "Array.prototype.findLast": "18"},
    "Go": {"generics": "1.18",
           "errors.Join": "1.20",
           "the built-in min and max functions": "1.21",
           "range over integers": "1.22"},
}
DB_VERSIONS = {"PostgreSQL": ["9.6", "10", "11", "13", "15", "16"],
               "MySQL": ["5.6", "5.7", "8.0"]}
DB_FEATURES = {
    "PostgreSQL": {"JSONB columns": "9.4", "stored procedures (CREATE PROCEDURE)": "11",
                   "generated columns": "12", "the MERGE command": "15",
                   "UNIQUE NULLS NOT DISTINCT constraints": "15"},
    "MySQL": {"the native JSON data type": "5.7", "window functions": "8.0",
              "recursive common table expressions": "8.0"},
}


def _ver(v):
    """'3.10' -> (3, 10): версии сравниваем как кортежи, а не как строки
    (иначе '3.9' > '3.10' по алфавиту)."""
    return tuple(int(x) for x in v.split("."))


def feature_supported(version, min_version):
    """'yes', если version >= min_version, иначе 'no'."""
    return "yes" if _ver(version) >= _ver(min_version) else "no"


# ---------------------------------------------------------------------------
# 4. Тексты «знаний о мире» — нужны ТОЛЬКО для локального претрейна маленькой
#    модели (у настоящей LLM они уже есть в весах). Генератор датасета их не
#    кладёт в память.
# ---------------------------------------------------------------------------
def world_knowledge_sentences():
    out = []
    names = {"tree_nut": "tree nuts", "peanut": "peanuts", "shellfish": "shellfish",
             "lactose": "dairy", "vegetarian": "meat or fish", "coeliac": "gluten"}
    for dish, table in DISHES.items():
        for r, lab in table.items():
            if lab == "bad":
                out.append(f"Classic {dish} contains {names[r]}.")
            else:
                out.append(f"Classic {dish} does not contain {names[r]}.")
    for city, off in CITY_UTC.items():
        sign = "+" if off >= 0 else "-"
        out.append(f"{city} is in the UTC{sign}{abs(off)} time zone.")
    for fam, feats in RUNTIME_FEATURES.items():
        for f, v in feats.items():
            out.append(f"{f} was introduced in {fam} {v}.")
    for fam, feats in DB_FEATURES.items():
        for f, v in feats.items():
            out.append(f"{f} were introduced in {fam} {v}.")
    return out
