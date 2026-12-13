"""
templates.py — шаблоны текста для ячеек и вопросов (английский; русский можно
добавить вторым словарём с той же структурой).

Для каждого отношения задаём:
  subj / obj   — типы сущностей (obj=None -> значение-литерал, а не сущность)
  stmts        — формулировки факта. Их используем при ЗАПИСИ ячейки в память
                 (аугментация: без перефразировок знание плохо извлекается,
                 см. Physics of LMs 3.1) и как текст ячейки для RAG.
  q_seen       — вопросы, которые участвуют в записи (QA-пары для LoRA).
                 Тест на них = тип запроса "direct".
  q_held       — вопросы, которых при записи НЕ было. Тест = "paraphrase":
                 проверяет, обобщается ли адрес/содержимое на новую формулировку.
  np           — именная группа для многошаговых вопросов: "the lead of {x}".
                 Есть только у функциональных отношений «сущность -> сущность»,
                 у которых ровно один объект (иначе ответ был бы неоднозначным).
{s}/{o} — подлежащее/объект в утверждении, {x} — ссылка на подлежащее в вопросе
(имя или вложенная именная группа).
"""

REL = {
    # ----------------------------- сотрудник -----------------------------
    "person.team": dict(
        subj="person", obj="team", np="the team that {x} works in",
        stmts=["{s} works in {o}.", "{s} is a member of {o}.", "{s} belongs to {o}.",
               "{o} includes {s}.", "{s} is on {o}.", "{s} is part of {o}."],
        q_seen=["Which team does {x} work in?", "What team is {x} a member of?",
                "Which team is {x} on?"],
        q_held=["In which team is {x}?", "{x} belongs to which team?", "Name the team of {x}."]),
    "person.role": dict(
        subj="person", obj=None, np=None,
        stmts=["{s}'s role is {o}.", "{s} holds the {o} position.", "{s} works in the {o} role.",
               "The role of {s} is {o}.", "{s} is employed in the {o} role."],
        q_seen=["What is the role of {x}?", "What position does {x} hold?",
                "In which role does {x} work?"],
        q_held=["What is the job of {x}?", "What job title does {x} have?",
                "Which position is held by {x}?"]),
    "person.city": dict(
        subj="person", obj=None, np=None,
        stmts=["{s} lives in {o}.", "{s} is based in {o}.", "{s} works remotely from {o}.",
               "{s}'s home city is {o}.", "{s} resides in {o}.", "The city where {s} lives is {o}."],
        q_seen=["Where does {x} live?", "In which city is {x} based?", "What city does {x} live in?"],
        q_held=["Which city is home to {x}?", "Where is {x} based?",
                "Tell me the city where {x} lives."]),
    "person.manager": dict(
        subj="person", obj="person", np="the manager of {x}",
        stmts=["{s} reports to {o}.", "{o} is the manager of {s}.", "The manager of {s} is {o}.",
               "{o} manages {s}.", "{s}'s manager is {o}.", "{s} is managed by {o}."],
        q_seen=["Who is the manager of {x}?", "Who does {x} report to?", "Who manages {x}?"],
        q_held=["To whom does {x} report?", "Name the manager of {x}.",
                "Who is the direct manager of {x}?"]),
    "person.diet": dict(
        subj="person", obj=None, np=None,
        stmts=None,   # для диеты утверждения собираются из knowledge.RESTRICTION_PHRASES_3P
        q_seen=["What dietary restriction does {x} have?", "What food restriction does {x} have?",
                "Which diet restriction applies to {x}?"],
        q_held=["What should we keep in mind about food when inviting {x}?",
                "Tell me the dietary restriction of {x}.",
                "Is there anything {x} cannot eat, and what is it?"]),
    # ------------------------------- команда ------------------------------
    "team.lead": dict(
        subj="team", obj="person", np="the lead of {x}",
        stmts=["{o} leads {s}.", "{s} is led by {o}.", "The lead of {s} is {o}.",
               "{o} is the team lead of {s}.", "{o} heads {s}.", "{s} is headed by {o}."],
        q_seen=["Who leads {x}?", "Who is the lead of {x}?", "Who heads {x}?"],
        q_held=["Who is in charge of {x}?", "Name the team lead of {x}.", "Who runs {x}?"]),
    "team.channel": dict(
        subj="team", obj=None, np=None,
        stmts=["{s} uses the Slack channel {o}.", "The Slack channel of {s} is {o}.",
               "{s} discusses work in {o}.", "{s} coordinates in the {o} channel.",
               "Messages for {s} go to {o}."],
        q_seen=["What is the Slack channel of {x}?", "Which Slack channel does {x} use?",
                "Where does {x} discuss work on Slack?"],
        q_held=["In which Slack channel can I reach {x}?", "Name the Slack channel of {x}.",
                "What channel does {x} coordinate in?"]),
    # ------------------------------- сервис -------------------------------
    "service.owner": dict(
        subj="service", obj="team", np="the team that owns {x}",
        stmts=["{s} is owned by {o}.", "{o} owns {s}.", "{o} maintains {s}.",
               "{s} is maintained by {o}.", "The owner of {s} is {o}.", "{o} is responsible for {s}."],
        q_seen=["Which team owns {x}?", "Who owns {x}?", "Which team maintains {x}?"],
        q_held=["Which team is responsible for {x}?", "Name the owner team of {x}.",
                "{x} is owned by which team?"]),
    "service.runtime": dict(
        subj="service", obj=None, np=None,
        stmts=["{s} runs on {o}.", "{s} is built on {o}.", "The runtime of {s} is {o}.",
               "{s} uses the {o} runtime.", "{s} is deployed on {o}."],
        q_seen=["What runtime does {x} use?", "What does {x} run on?",
                "Which runtime version does {x} use?"],
        q_held=["On which runtime is {x} built?", "Name the runtime of {x}.",
                "Which language version powers {x}?"]),
    "service.database": dict(
        subj="service", obj=None, np=None,
        stmts=["{s} stores its data in {o}.", "{s} uses {o} as its database.",
               "The database of {s} is {o}.", "{s} keeps its records in {o}.",
               "{s} persists data to {o}."],
        q_seen=["Which database does {x} use?", "Where does {x} store its data?",
                "What database is behind {x}?"],
        q_held=["Name the database of {x}.", "What storage does {x} persist data to?",
                "Which DBMS does {x} rely on?"]),
    "service.depends": dict(
        subj="service", obj="service", np="the service that {x} depends on",
        stmts=["{s} depends on {o}.", "{s} calls {o} for its requests.", "{s} relies on {o}.",
               "{o} is a dependency of {s}.", "{s} cannot work without {o}."],
        q_seen=["Which service does {x} depend on?", "What does {x} rely on?",
                "Which service does {x} call?"],
        q_held=["Name the dependency of {x}.", "{x} cannot work without which service?",
                "What service is a dependency of {x}?"]),
    # ------------------------------- клиент -------------------------------
    "client.manager": dict(
        subj="client", obj="person", np="the account manager of {x}",
        stmts=["{o} is the account manager for {s}.", "{s} is handled by account manager {o}.",
               "The account manager of {s} is {o}.", "{o} manages the {s} account.",
               "{s}'s account is run by {o}."],
        q_seen=["Who is the account manager of {x}?", "Who handles the account of {x}?",
                "Who runs the account of {x}?"],
        q_held=["Name the account manager for {x}.", "Which colleague handles {x}?",
                "Who manages the account of {x}?"]),
    "client.service": dict(
        subj="client", obj="service", np="the service that {x} mainly uses",
        stmts=["{s} mainly uses {o}.", "{s} is a customer of {o}.",
               "The main service used by {s} is {o}.", "{s} relies mostly on {o}.",
               "{s} buys access to {o}."],
        q_seen=["Which of our services does {x} mainly use?", "What service is {x} a customer of?",
                "Which service does {x} use the most?"],
        q_held=["Name the main service used by {x}.", "What product does {x} rely on most?",
                "{x} is a customer of which service?"]),
    # ------------------- персона (личная память «я») ----------------------
    # У персоны свои шаблоны от первого лица. {x} не нужен.
    "user.team": dict(
        subj="user", obj="team", np="my team",
        stmts=["I work in {o}.", "I am a member of {o}.", "My team is {o}.", "I belong to {o}."],
        q_seen=["Which team do I work in?", "What is my team?", "Which team am I on?"],
        q_held=["Name my team.", "In which team am I?", "I belong to which team?"]),
    "user.home_city": dict(
        subj="user", obj=None, np=None,
        stmts=["I live in {o}.", "My home is in {o}.", "I am based in {o}.", "I reside in {o}."],
        q_seen=["Where do I live?", "In which city am I based?", "What is my home city?"],
        q_held=["Which city do I reside in?", "Where is my home?", "Tell me where I live."]),
    "user.parents_city": dict(
        subj="user", obj=None, np=None,
        stmts=["My parents live in {o}.", "My parents' home is in {o}.",
               "My parents are based in {o}.", "My parents reside in {o}."],
        q_seen=["Where do my parents live?", "In which city are my parents based?",
                "What city is my parents' home in?"],
        q_held=["Which city do my parents reside in?", "Where is my parents' home?",
                "Tell me where my parents live."]),
    "user.python": dict(
        subj="user", obj=None, np=None,
        stmts=["The Python on my personal PC is version {o}.",
               "My personal computer has Python {o} installed.",
               "I have Python {o} on my personal PC.", "My personal PC runs Python {o}."],
        q_seen=["Which Python version is on my personal PC?",
                "What Python version does my personal computer have?",
                "Which Python do I have on my personal PC?"],
        q_held=["Tell me the Python version installed on my personal PC.",
                "What version of Python runs on my personal computer?",
                "My personal PC has which Python version?"]),
    "user.diet": dict(
        subj="user", obj=None, np=None, stmts=None,
        q_seen=["What dietary restrictions do I have?", "What food restrictions do I have?",
                "Which diet restrictions apply to me?"],
        q_held=["Tell me my dietary restrictions.", "Is there any food I must avoid, and why?",
                "What should I keep in mind about my food?"]),
}

# Отношения, которые могут быть промежуточным звеном цепочки (функциональные,
# объект — сущность). user.team тоже, но только как стартовое звено.
NP_RELATIONS = [r for r, spec in REL.items() if spec["np"] is not None]

# --------------------- шаблоны косвенных (bridge) вопросов --------------------
# Именованные: сущность названа (или задана цепочкой), нужен мостик из знаний.
BRIDGE_NAMED = {
    "diet": ["Is classic {dish} safe for {x} to eat?", "Can {x} safely eat classic {dish}?",
             "We are ordering lunch: would classic {dish} be fine for {x}?"],
    "tz": ["When it is {h}:00 in Moscow, what time is it for {x}?",
           "If we schedule a call with {x} at {h}:00 Moscow time, what is their local time?",
           "A meeting starts at {h}:00 Moscow time. What time is that for {x}?"],
    "runtime": ["Can {x} use {feature}?", "Is {feature} available in {x}?",
                "Could the developers of {x} use {feature}?"],
    "database": ["Can {x} use {feature} in its database?",
                 "Does the database of {x} support {feature}?",
                 "Is {feature} available in the database of {x}?"],
}

# Персональные косвенные: сущность НЕ названа, в вопросе нет слов из ячейки.
# Это сценарий InMind/«аллергия и макаруны».
BRIDGE_PERSONA = {
    "diet": ["Would classic {dish} be a safe choice for my dinner tonight?",
             "I'm thinking of ordering classic {dish} for myself. Is that okay for me?",
             "Is classic {dish} something I could eat at the office party?"],
    "home_tz": ["The all-hands starts at {h}:00 Moscow time. What time will it be for me?",
                "If a call is set for {h}:00 Moscow time, what will my local time be?",
                "A webinar begins at {h}:00 Moscow time. What time is that where I am?"],
    "parents_tz": ["If I phone my mom and dad at {h}:00 Moscow time, what time will it be for them?",
                   "When it's {h}:00 in Moscow, what time is it at my mom and dad's place?",
                   "I want to video-call mom and dad at {h}:00 Moscow time. What time is it for them?"],
    "python": ["Can I use {feature} in my hobby scripts?",
               "Will {feature} work in the scripts I write in my free time?",
               "Is {feature} usable for my side-project code at home?"],
}

UNKNOWN = "unknown"   # единый ответ на негативные запросы

# Сколько первых шаблонов в каждом списке мостиков считаются «видимыми» (seen):
# только их можно использовать при записи ячеек и при обучении адресации.
# Остальные (held) встречаются только в тесте — честная проверка обобщения.
N_SEEN_BRIDGE = 2


def bridge_split(templates, tpl):
    """'seen' или 'held' для шаблона мостика по его позиции в списке."""
    return "seen" if templates.index(tpl) < N_SEEN_BRIDGE else "held"


def rel_split(rel, tpl):
    """'seen' или 'held' для шаблона вопроса отношения."""
    return "seen" if tpl in REL[rel]["q_seen"] else "held"
