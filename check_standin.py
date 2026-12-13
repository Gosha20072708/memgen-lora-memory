"""
check_standin.py — что умеет модель-заменитель LLM (только для локального пилота).

Меряет на 40 случайных запросах каждого вида:
  * ответы ИЗ ВЕСОВ на «знакомом» мире претрейна (seed 1001) — по типам запросов;
  * знания-мостики (блюда, часовые пояса, версии);
  * тестовый мир без памяти: доля ответов 'unknown' (контроль, что фактов нет в весах);
  * чтение из контекста: прямой вопрос + 5 случайных фактов-дистракторов, свежий мир.
Пишет results_dir/standin.json.

Запуск: python check_standin.py <ckpt> <data_dir> <results_dir>
"""
import json
import random
import sys

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import generator
import pretrain
from evaluate import LM
from lm_format import format_prompt, is_correct, parse_answer

torch.set_num_threads(2)


def main(ck, data, res, n=40):
    tok = AutoTokenizer.from_pretrained(ck)
    lm = LM(AutoModelForCausalLM.from_pretrained(ck).eval(), tok)
    rng = random.Random(1)
    out = {}
    ev = generator.build_dataset(7)[0]
    forbid = [e["name"] for e in ev["entities"].values()]
    _, cells, _, qs, _ = generator.build_dataset(1001, forbidden_names=forbid, cue_filter=False)
    cb = {c["id"]: c for c in cells}
    for t in ["direct", "paraphrase", "multihop", "bridge_named", "multihop_bridge", "negative"]:
        sub = [q for q in qs if q["type"] == t and not any(cb[g]["persona"] for g in q["gold"])]
        sub = rng.sample(sub, min(n, len(sub)))
        out[f"from_weights/{t}"] = round(sum(is_correct(parse_answer(lm.generate(format_prompt(q["question"]))[0]),
                                                         q["aliases"]) for q in sub) / len(sub), 3)
    _, wk = pretrain.wk_examples()
    sub = rng.sample(wk, n)
    out["world_knowledge_bridges"] = round(sum(is_correct(parse_answer(lm.generate(p)[0]),
                                                          [t.split("Answer:")[-1].strip()]) for p, t in sub) / n, 3)
    tq = [json.loads(l) for l in open(f"{data}/queries.jsonl")]
    sub = rng.sample([q for q in tq if q["gold"]], n)
    out["test_world_no_memory_says_unknown"] = round(sum(
        parse_answer(lm.generate(format_prompt(q["question"]))[0]).strip().lower() == "unknown" for q in sub) / n, 3)
    _, cells2, _, qs2, _ = generator.build_dataset(9999, cue_filter=False)
    cb2 = {c["id"]: c for c in cells2}
    sub = rng.sample([q for q in qs2 if q["type"] == "direct"], n)
    ok = 0
    for q in sub:
        ids = list(dict.fromkeys(q["gold"] + rng.sample(list(cb2), 5)))
        rng.shuffle(ids)
        ok += is_correct(parse_answer(lm.generate(format_prompt(q["question"], [cb2[i]["text"] for i in ids]))[0]),
                         q["aliases"])
    out["read_from_context/direct_6_facts"] = round(ok / n, 3)
    json.dump(out, open(f"{res}/standin.json", "w"), indent=1)
    print(out)


if __name__ == "__main__":
    main(*sys.argv[1:4])
