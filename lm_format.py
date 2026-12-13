"""
lm_format.py — единый формат промптов/ответов и проверка ответа.

Один и тот же формат используют претрейн маленькой модели и оценка; формат
не привязан к конкретной модели.

Промпт:
    Context:            <- только у методов, которые кладут текст в контекст
    - факт 1
    - факт 2
    Question: ...
Ответ модели:
    Steps: A > B        <- необязательная цепочка (для многошаговых/мостиков)
    Answer: ...
"""
import re

ANSWER_PREFIX = "Answer:"


def format_prompt(question, context=None):
    """Собирает промпт. context — список текстов ячеек или None (closed-book)."""
    s = ""
    if context:
        s += "Context:\n" + "".join(f"- {t}\n" for t in context)
    return s + f"Question: {question}\n"


def gold_steps(q, cell_by_id):
    """Цепочка промежуточных значений, которую модель учится выписывать перед
    ответом (аналог короткого CoT). Для одношаговых и негативов — None."""
    t = q["type"]
    if t == "multihop":
        vals = [cell_by_id[g]["answer"] for g in q["gold"][:-1]]
    elif t in ("bridge_named", "indirect_persona", "multihop_bridge"):
        vals = []
        for g in q["gold"]:
            c = cell_by_id[g]
            vals.append(f"Python {c['answer']}" if c["rel"] == "user.python" else c["answer"])
    else:
        return None
    return " > ".join(vals)


def format_target(answer, steps=None):
    """Целевая строка ответа для обучения."""
    return (f"Steps: {steps}\n" if steps else "") + f"{ANSWER_PREFIX} {answer}"


def parse_answer(generated):
    """Достаёт ответ из сгенерированного текста: первая строка после 'Answer:'."""
    if ANSWER_PREFIX not in generated:
        return generated.strip().split("\n")[0]
    return generated.split(ANSWER_PREFIX)[-1].strip().split("\n")[0]


def normalize(s):
    """Нормализация для exact match: регистр, пунктуация, артикль/слово team."""
    s = s.lower()
    s = re.sub(r"[^a-z0-9.:]+", " ", s)       # точку и двоеточие оставляем: '3.10', '14:00'
    s = re.sub(r"\s+", " ", s).strip().rstrip(".")
    s = re.sub(r"^(the |team )+", "", s)
    return s


def is_correct(pred, aliases):
    return normalize(pred) in {normalize(a) for a in aliases}
