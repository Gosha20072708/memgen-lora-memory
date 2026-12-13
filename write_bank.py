"""
write_bank.py — фаза «dreaming»: записывает все ячейки датасета в LoRA-адаптеры.

  python write_bank.py --model ckpt_final --data data --out results_v2/lora_bank.pt --mode v2

Режим v2 дополнительно учит каждую ячейку отвечать 'unknown' на посторонние вопросы,
выписывать свой факт шагом рассуждения и не портить посторонние знания
(для этого заранее считаются ответы базовой модели на вопросы-«пробники»).
"""
import argparse
import json
import os
import random
import time

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from lora_memory import LoRABank

# вопросы, на которых оценивается локальность в evaluate.py, при записи НЕ используем
EVAL_LOCALITY_SEED, EVAL_LOCALITY_N = 3, 120


def locality_probes(lm_generate, n=30):
    """Вопросы о мире + ответ БАЗОВОЙ модели (без памяти) как цель записи."""
    from pretrain import wk_examples
    _, wk = wk_examples()
    held = set(p for p, _ in random.Random(EVAL_LOCALITY_SEED).sample(wk, EVAL_LOCALITY_N))
    pool = [p for p, _ in wk if p not in held]
    probes = random.Random(7).sample(pool, n)
    return [(p, lm_generate(p).strip()) for p in probes]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ckpt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", default="v2", choices=["v1", "v2"])
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--steps", type=int, default=80)
    a = ap.parse_args()
    torch.set_num_threads(2)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        a.model, dtype=torch.bfloat16 if dev == "cuda" else torch.float32).to(dev).eval()
    from evaluate import LM
    lm = LM(model, tok)
    probes = locality_probes(lambda p: lm.generate(p)[0]) if a.mode == "v2" else []
    bank = LoRABank(model, tok, rank=a.rank, write_mode=a.mode, locality_probes=probes)
    cells = [json.loads(l) for l in open(f"{a.data}/cells.jsonl")]
    t0 = time.time()
    for i, c in enumerate(cells):
        bank.write_cell(c, seed=i, max_steps=a.steps)
        if i % 25 == 0:
            print(f"written {i+1}/{len(cells)} cells, {time.time()-t0:.0f}s", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    bank.save(a.out)
    print("saved", a.out, f"{time.time()-t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
