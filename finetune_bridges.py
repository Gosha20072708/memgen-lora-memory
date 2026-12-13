"""
finetune_bridges.py — 2-й этап локального претрейна маленькой модели (только для
песочницы без настоящей LLM). После 1-го этапа модель хорошо отвечает из весов,
но плохо знает таблицы «знаний о мире» (блюда/часовые пояса/версии). Этот этап
доучивает их, не давая забыть knowledge-миры (cbqa) и формат.

Запуск: python finetune_bridges.py <init_ckpt> <out_ckpt> [steps]
"""
import random
import sys

import torch
from transformers import LlamaForCausalLM, PreTrainedTokenizerFast

import pretrain

torch.set_num_threads(2)


def main(init, out, steps=800):
    rng = random.Random(1)
    tok = PreTrainedTokenizerFast.from_pretrained(init)
    model = LlamaForCausalLM.from_pretrained(init)
    know, _ = pretrain.load_worlds()
    cb = pretrain.cb_examples(know)
    st = pretrain.stmt_texts(know)
    wk_s, wk_qa = pretrain.wk_examples()
    opt = torch.optim.AdamW(model.parameters(), lr=5e-4, weight_decay=0.01)
    # смесь: знания-мостики (QA) + повторение closed-book QA + утверждения
    groups = [(0.45, 48, lambda: pretrain.encode_pair(tok, *rng.choice(wk_qa))),
              (0.10, 32, lambda: pretrain.encode_text(tok, " ".join(rng.sample(wk_s, 8)))),
              (0.35, 48, lambda: pretrain.encode_pair(tok, *rng.choice(cb))),
              (0.10, 32, lambda: pretrain.encode_text(tok, " ".join(rng.sample(st, 8))))]
    model.train()
    hist = []
    for s in range(1, steps + 1):
        w, bs, fn = rng.choices(groups, [g[0] for g in groups])[0]
        ids, att, lab = pretrain.collate(tok, [fn() for _ in range(bs)])
        loss = model(input_ids=ids, attention_mask=att, labels=lab).loss
        loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step(); opt.zero_grad()
        hist.append(loss.item())
        if s % 100 == 0:
            print(f"step {s} loss={sum(hist[-100:])/100:.3f}", flush=True)
    model.save_pretrained(out); tok.save_pretrained(out)


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2], int(sys.argv[3]) if len(sys.argv) > 3 else 800)
