"""
pretrain.py — ТОЛЬКО для локальной проверки без доступа к настоящей LLM.

Как получен чекпоинт пилота:
  этап 1: python pretrain.py 4000      -> берём сохранение на шаге 2000 (ckpt после 2000 шагов)
  этап 2: python finetune_bridges.py <ckpt_2000> <ckpt_final> 800
Честное ограничение: за доступный на CPU бюджет модель хорошо отвечает ИЗ ВЕСОВ,
но так и не научилась надёжно читать факты из контекста (2.5% на прямых вопросах
с 6 фактами, см. results_final/standin.json). Поэтому текстовые методы в пилоте
оцениваются только по адресации.

Обучает с нуля маленькую модель архитектуры Llama (как у Qwen/Llama, но ~4M
параметров), чтобы прогнать весь конвейер оценки. Остальные скрипты принимают
любую causal LM из transformers через --model.

Что модель должна вынести из «претрейна» (аналог того, что умеет настоящая LLM):
  1. знания о мире для мостиков (блюда, часовые пояса, версии)  -> группа "wk"
  2. факты нескольких «knowledge-миров» в весах + их извлечение -> "stmt", "cbqa"
  3. чтение фактов из контекста (в т. ч. многошаговое, с Steps) -> "read", "long"
  4. ответ "unknown", если информации нет (в весах или в контексте)
Тестовый мир (seed 7) здесь НЕ используется: имена всех миров претрейна
запрещено совпадать с его именами.
"""
import json
import math
import os
import random
import sys
import time

import torch
from tokenizers import Tokenizer, decoders, models, pre_tokenizers, processors, trainers
from transformers import LlamaConfig, LlamaForCausalLM, PreTrainedTokenizerFast

from generator import build_dataset
from knowledge import (CITY_UTC, DB_FEATURES, DB_VERSIONS, DISHES, RESTRICTIONS, RUNTIME_FEATURES,
                       RUNTIME_VERSIONS, feature_supported, local_time, world_knowledge_sentences)
from lm_format import format_prompt, format_target, gold_steps

torch.set_num_threads(2)          # в песочнице 2 ядра CPU
OUT = "ckpt"
EVAL_SEED = 7                     # тестовый мир — его имена запрещены в претрейне
KNOW_SEEDS = [1001, 1002, 1003, 1004]           # миры, факты которых модель «знает» из весов
READ_SEEDS = list(range(2001, 2201))            # миры только для чтения из контекста


# ---------------------------------------------------------------------------
# Данные
# ---------------------------------------------------------------------------
def load_worlds():
    ev_world = build_dataset(EVAL_SEED)[0]
    forbid = [e["name"] for e in ev_world["entities"].values()]
    know = [build_dataset(s, forbidden_names=forbid, cue_filter=False) for s in KNOW_SEEDS]
    read = [build_dataset(s, forbidden_names=forbid, cue_filter=False) for s in READ_SEEDS]
    return know, read


def cb_examples(know):
    """Closed-book QA по knowledge-мирам: все запросы + вопросы по каждой ячейке
    во всех шаблонах (аугментация, иначе факт хранится, но плохо извлекается)."""
    from templates import REL
    from generator import cap, ref
    out = []
    for world, cells, _, qs, _ in know:
        cb = {c["id"]: c for c in cells}
        for q in qs:
            # у каждого мира своя персона «я»; её факты НЕ кладём в веса (иначе в весах
            # окажутся противоречивые «я живу в X»). Без памяти про «меня» ответ — unknown.
            if any(cb[g]["persona"] for g in q["gold"]):
                out.append((format_prompt(q["question"]), format_target("unknown")))
            else:
                out.append((format_prompt(q["question"]), format_target(q["answer"], gold_steps(q, cb))))
        for c in cells:
            spec = REL[c["rel"]]
            x = ref(world, c["s"]) if c["s"] != "USER" else ""
            for t in spec["q_seen"] + spec["q_held"]:
                ans = "unknown" if c["persona"] else c["answer"]
                out.append((format_prompt(cap(t.format(x=x))), format_target(ans)))
    return out


def stmt_texts(know):
    """Утверждения knowledge-миров (все перефразировки) — обычный LM-текст."""
    return [t for _, cells, _, _, _ in know for c in cells if not c["persona"] for t in c["write_texts"]]


def wk_examples(rng_seed=0):
    """Знания о мире: утверждения + QA, из которых модель выучит мостики."""
    rng = random.Random(rng_seed)
    sents = world_knowledge_sentences()
    qa = []
    for d in DISHES:
        for r, lab in DISHES[d].items():
            qa.append((format_prompt(f"Is classic {d} safe for someone with {RESTRICTIONS[r]}?"),
                       format_target("no" if lab == "bad" else "yes")))
    for c in CITY_UTC:
        for h in range(0, 24):
            qa.append((format_prompt(f"When it is {h}:00 in Moscow, what time is it in {c}?"),
                       format_target(local_time(h, c))))
    for fam, feats in RUNTIME_FEATURES.items():
        for f, mv in feats.items():
            for v in RUNTIME_VERSIONS[fam]:
                qa.append((format_prompt(f"Is {f} available in {fam} {v}?"),
                           format_target(feature_supported(v, mv))))
    for fam, feats in DB_FEATURES.items():
        for f, mv in feats.items():
            for v in DB_VERSIONS[fam]:
                qa.append((format_prompt(f"Is {f} available in {fam} {v}?"),
                           format_target(feature_supported(v, mv))))
    return sents, qa


CUR = {"kmax": 30, "simple": False}   # curriculum: потолок дистракторов и «только простые вопросы»
SIMPLE = ("direct", "paraphrase", "negative")


def reading_example(ds, rng, long=False):
    """Пример на чтение: золотые факты + дистракторы в контексте, вопрос, ответ.
    С вероятностью 0.1 убираем одну золотую ячейку -> правильный ответ 'unknown'
    (учим отвечать только по контексту, а не угадывать)."""
    world, cells, _, qs, _ = ds
    cb = {c["id"]: c for c in cells}
    q = rng.choice([x for x in qs if x["type"] in SIMPLE] if CUR["simple"] else qs)
    gold = list(q["gold"])
    answer, steps = q["answer"], gold_steps(q, cb)
    if gold and rng.random() < 0.1:
        gold.pop(rng.randrange(len(gold)))
        answer, steps = "unknown", None
    if long:
        ctx_ids = [c["id"] for c in cells if c["id"] not in set(q["gold"]) - set(gold)]
    else:
        extra = list(q.get("distractors", []))
        pool = [c["id"] for c in cells if c["id"] not in q["gold"]]
        k = rng.randint(0, CUR["kmax"])
        ctx_ids = gold + extra + rng.sample(pool, min(k, len(pool)))
        ctx_ids = list(dict.fromkeys(ctx_ids))
    rng.shuffle(ctx_ids)
    # в контексте факт может стоять в любой из своих формулировок
    ctx = [rng.choice(cb[i]["write_texts"]) for i in ctx_ids]
    return format_prompt(q["question"], ctx), format_target(answer, steps)


# ---------------------------------------------------------------------------
# Токенизатор: byte-level BPE (без UNK — любые новые имена разбиваются на куски)
# ---------------------------------------------------------------------------
def train_tokenizer(texts, vocab=3000):
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    tr = trainers.BpeTrainer(vocab_size=vocab, special_tokens=["<pad>", "<eos>"],
                             initial_alphabet=pre_tokenizers.ByteLevel.alphabet())
    tok.train_from_iterator(texts, tr)
    hf = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token="<pad>", eos_token="<eos>")
    return hf


# ---------------------------------------------------------------------------
# Батчи: loss только на ответной части для QA, на всём тексте — для утверждений
# ---------------------------------------------------------------------------
def encode_pair(tok, prompt, target):
    p = tok(prompt, add_special_tokens=False)["input_ids"]
    t = tok(target, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return p + t, [-100] * len(p) + t


def encode_text(tok, text):
    ids = tok(text, add_special_tokens=False)["input_ids"] + [tok.eos_token_id]
    return ids, list(ids)


def collate(tok, items):
    L = max(len(x) for x, _ in items)
    ids = torch.full((len(items), L), tok.pad_token_id)
    lab = torch.full((len(items), L), -100)
    att = torch.zeros((len(items), L), dtype=torch.long)
    for i, (x, y) in enumerate(items):
        ids[i, :len(x)] = torch.tensor(x)
        lab[i, :len(y)] = torch.tensor(y)
        att[i, :len(x)] = 1
    return ids, att, lab


def main(steps=5000, init=None):
    rng = random.Random(0)
    os.makedirs(OUT, exist_ok=True)
    t0 = time.time()
    know, read = load_worlds()
    cb = cb_examples(know)
    st = stmt_texts(know)
    wk_s, wk_qa = wk_examples()
    print(f"data built in {time.time()-t0:.1f}s: cb={len(cb)} stmt={len(st)} wk={len(wk_s)}+{len(wk_qa)}", flush=True)

    if init:
        # продолжаем обучение: токенизатор и веса берём из чекпоинта
        tok = PreTrainedTokenizerFast.from_pretrained(init)
    else:
        # токенизатор учим на тексте претрейна (тестовый мир не используется)
        sample = st + wk_s + [p + t for p, t in cb[:20000]] + \
                 [p + t for p, t in (reading_example(rng.choice(read), rng) for _ in range(3000))]
        tok = train_tokenizer(sample)
    tok.save_pretrained(OUT)

    cfg = LlamaConfig(vocab_size=len(tok), hidden_size=256, intermediate_size=688,
                      num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=4,
                      max_position_embeddings=4096, tie_word_embeddings=True,
                      pad_token_id=tok.pad_token_id, eos_token_id=tok.eos_token_id,
                      bos_token_id=tok.eos_token_id)
    model = LlamaForCausalLM.from_pretrained(init) if init else LlamaForCausalLM(cfg)
    print("params (M):", round(sum(p.numel() for p in model.parameters()) / 1e6, 2), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=0.01, betas=(0.9, 0.95))

    # группы данных: (вес выборки, размер батча, функция-источник одного примера)
    def g_stmt():
        return encode_text(tok, " ".join(rng.sample(st, 8)))
    def g_cb():
        return encode_pair(tok, *rng.choice(cb))
    def g_wk():
        if rng.random() < 0.3:
            return encode_text(tok, " ".join(rng.sample(wk_s, 8)))
        return encode_pair(tok, *rng.choice(wk_qa))
    def g_read():
        return encode_pair(tok, *reading_example(rng.choice(read), rng))
    def g_copy():
        # вспомогательная задача «повтори»: случайные факты, затем тот же текст ещё раз;
        # loss только на повторе. Даёт плотный сигнал на копирование имён из контекста
        # (без этого маленькая модель не научилась читать контекст за 1800 шагов).
        text = " ".join(rng.sample(st, rng.randint(1, 3)))
        return encode_pair(tok, text + "\nRepeat:", " " + text)
    def g_long():
        return encode_pair(tok, *reading_example(rng.choice(read), rng, long=True))
    # веса групп — как в прогоне, из которого взят чекпоинт для пилота (шаг 2000 из 4000)
    groups = {"stmt": (0.06, 32, g_stmt), "cbqa": (0.18, 48, g_cb), "wk": (0.10, 48, g_wk),
              "copy": (0.18, 32, g_copy), "read": (0.43, 16, g_read), "long": (0.05, 2, g_long)}
    names = list(groups)
    weights = [groups[n][0] for n in names]

    warm = 200
    def lr_at(s):     # линейный разогрев + косинус до 10% от пика
        if s < warm:
            return 1e-3 * s / warm
        return 1e-4 + 0.5 * (1e-3 - 1e-4) * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

    model.train()
    hist = {n: [] for n in names}
    t0 = time.time()
    for s in range(1, steps + 1):
        # curriculum: сначала 0-4 дистрактора, к 40% обучения — до 30; длинный контекст — во второй половине
        CUR["kmax"] = int(min(30, 4 + 26 * s / (0.4 * steps)))
        # CUR["simple"] = s < 0.2 * steps   # пробовали curriculum по типам вопросов — на чтение не помогло
        w_now = [w if (n != "long" or s > steps // 2) else 0.0 for n, w in zip(names, weights)]
        g = rng.choices(names, w_now)[0]
        _, bs, fn = groups[g]
        ids, att, lab = collate(tok, [fn() for _ in range(bs)])
        for pg in opt.param_groups:
            pg["lr"] = lr_at(s)
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
        hist[g].append(loss.item())
        if s % 100 == 0:
            msg = " ".join(f"{n}={sum(hist[n][-20:])/max(1,len(hist[n][-20:])):.3f}" for n in names)
            print(f"step {s} {time.time()-t0:.0f}s lr={lr_at(s):.2e} {msg}", flush=True)
        if s % 500 == 0 or s == steps:
            model.save_pretrained(OUT)
    json.dump({n: v[-50:] for n, v in hist.items()}, open(f"{OUT}/loss_tail.json", "w"))
    print("done", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else 5000, sys.argv[2] if len(sys.argv) > 2 else None)
