"""
evaluate.py — прогон всех методов и метрик на сгенерированном датасете.

Методы (слева — что лежит в «памяти», справа — как читаем):
  closed_book         ничего                      модель отвечает из весов (контроль утечки)
  oracle_text         золотые ячейки текстом      верхняя граница чтения из контекста
  oracle_lora_latent  золотые LoRA включены       верх для «чисто параметрического» ответа
  oracle_lora_decode  золотые LoRA -> декод notes  отделяет потери декодирования от адресации
  rag_bm25 / rag_tfidf / rag_hidden  top-10 текстов ячеек в контекст (однораундовый RAG)
  rag_iter            BM25, 4 раунда, запрос расширяется найденным текстом (итеративный RAG)
  long_context        все ячейки в контексте
  kv_lora_latent      Static KV: top-3 адреса (BM25 по ключам) -> включить их LoRA -> ответ
  kv_lora_decode      Static KV: top-4 адреса -> декодировать notes -> ответ по notes
  mr_lora             ИССЛЕДУЕМЫЙ: многораундовое чтение, 4 раунда; после каждого раунда
                      декодированная заметка уточняет следующий адресный запрос
  mr_lora_latent      те же ячейки, что выбрал mr_lora, но ответ без текста — все LoRA включены

Метрики (по типам запросов): Answer Acc, Recall (по найденному набору; у RAG это
Recall@10), All-Evidence, доля отказов на позитивных, точность отказа на негативных,
токены промпта, число вызовов LM, раунды памяти, время. Отдельно: локальность
(портят ли включённые LoRA посторонние знания) и качество записи ячеек.

Запуск (модель-заменитель):  python evaluate.py --model ckpt_final --data data
--model принимает и имя модели из Hugging Face (флаг --fewshot добавляет примеры в промпт);
на настоящей LLM конвейер не запускался.
"""
import argparse
import json
import os
import random
import statistics
import time
from collections import defaultdict

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from generator import tokenize
from lm_format import format_prompt, is_correct, normalize, parse_answer
from lora_memory import NOTE_PROMPT, LoRABank

UNKNOWN = "unknown"

# Короткие демонстрации формата для настоящей LLM (у маленькой модели формат выучен в претрейне)
FEWSHOT = ("Answer using only the context if it is given; if the information is missing, answer 'unknown'.\n"
           "Context:\n- Team Orla is led by Mika Senn.\n- Mika Senn lives in Tokyo.\n"
           "Question: In which city does the lead of team Orla live?\nSteps: Mika Senn\nAnswer: Tokyo\n\n"
           "Question: Which team owns abc-api?\nAnswer: unknown\n\n")


# ---------------------------------------------------------------------------
# Генерация (жадная, с KV-кэшем)
# ---------------------------------------------------------------------------
class LM:
    def __init__(self, model, tok, fewshot=False, max_new=32):
        self.model, self.tok, self.max_new = model, tok, max_new
        self.prefix = FEWSHOT if fewshot else ""

    @torch.no_grad()
    def generate(self, prompt, use_prefix=True):
        """Возвращает (текст, число токенов промпта, число сгенерированных токенов)."""
        tok = self.tok
        text = (self.prefix if use_prefix else "") + prompt
        dev = self.model.device
        ids = torch.tensor([tok(text, add_special_tokens=False)["input_ids"]], device=dev)
        out = self.model(input_ids=ids, use_cache=True)
        past, nxt = out.past_key_values, out.logits[0, -1].argmax().item()
        gen = []
        for _ in range(self.max_new):
            if nxt == tok.eos_token_id:
                break
            gen.append(nxt)
            s = tok.decode(gen)
            if "Answer:" in s and s.rstrip(" ").endswith("\n") and s.split("Answer:")[-1].strip():
                break                                   # ответ уже выписан до конца строки
            out = self.model(input_ids=torch.tensor([[nxt]], device=dev), past_key_values=past, use_cache=True)
            past, nxt = out.past_key_values, out.logits[0, -1].argmax().item()
        return tok.decode(gen), ids.shape[1], len(gen)

    @torch.no_grad()
    def embed(self, text):
        """Адресный вектор из скрытых состояний LLM: среднее последнего слоя."""
        ids = torch.tensor([self.tok(text, add_special_tokens=False)["input_ids"]], device=self.model.device)
        h = self.model(input_ids=ids, output_hidden_states=True).hidden_states[-1][0].float()
        v = h.mean(0)
        return (v / v.norm()).cpu().numpy()


# ---------------------------------------------------------------------------
# Адресация / поиск: статические ключи ячеек
# ---------------------------------------------------------------------------
class Retriever:
    def __init__(self, cells, kind, lm=None):
        self.cells, self.kind = cells, kind
        self.ids = [c["id"] for c in cells]
        self.tie = np.random.default_rng(0).random(len(cells))   # случайный разрыв ничьих
        texts = [c["text"] for c in cells]
        if kind == "bm25multi":
            # несколько адресов на ячейку: её утверждения + «видимые» вопросы, на которых
            # ячейка записывалась (отложенные формулировки в ключ НЕ попадают)
            texts = [" ".join([c["text"]] + c["write_texts"] + [q for q, _ in c["write_qa"]]) for c in cells]
            kind = self.kind = "bm25"
        if kind == "bm25":
            from rank_bm25 import BM25Okapi
            self.bm = BM25Okapi([tokenize(t) for t in texts])
        elif kind == "tfidf":
            from sklearn.feature_extraction.text import TfidfVectorizer
            self.vec = TfidfVectorizer(tokenizer=tokenize, lowercase=False, token_pattern=None)
            self.M = self.vec.fit_transform(texts)
        elif kind == "hidden":
            self.lm = lm
            self.K = np.stack([lm.embed(t) for t in texts])
        else:
            raise ValueError(kind)

    def top_score(self, query):
        """Score лучшего адреса (для порога «не читать память»)."""
        return float(max(self.bm.get_scores(tokenize(query))))

    def rank(self, query):
        if self.kind == "bm25":
            s = self.bm.get_scores(tokenize(query))
        elif self.kind == "tfidf":
            s = (self.M @ self.vec.transform([query]).T).toarray()[:, 0]
        else:
            s = self.K @ self.lm.embed(query)
        order = np.lexsort((self.tie, -np.asarray(s)))
        return [self.ids[i] for i in order]


# ---------------------------------------------------------------------------
# Методы. Каждый возвращает dict: pred, retrieved, calls, ptok, gtok, rounds
# ---------------------------------------------------------------------------
class Runner:
    def __init__(self, lm, bank, cells, retr, long_order):
        self.lm, self.bank, self.retr = lm, bank, retr
        self.no_answer = False      # режим «только адресация»: ответ не генерируем
        self.defer_tau = float("-inf")   # порог отказа от чтения памяти (калибруется на другом мире)
        self.cell = {c["id"]: c for c in cells}
        self.long_order = long_order

    def _answer(self, q, ctx_ids=None, ctx_texts=None):
        ctx = ctx_texts if ctx_texts is not None else ([self.cell[i]["text"] for i in ctx_ids] if ctx_ids else None)
        prompt = format_prompt(q["question"], ctx)
        if self.no_answer:
            # считаем только размер промпта: адресация и стоимость не зависят от читателя
            return "", len(self.lm.tok(self.lm.prefix + prompt, add_special_tokens=False)["input_ids"]), 0, ""
        g, pt, gt = self.lm.generate(prompt)
        return parse_answer(g), pt, gt, g

    def _decode(self, cid):
        """Декодирует содержимое ячейки из её LoRA (включена только она)."""
        self.bank.activate([cid])
        g, pt, gt = self.lm.generate(NOTE_PROMPT, use_prefix=False)
        self.bank.deactivate()
        return g.strip().split("\n")[0], pt, gt

    @torch.no_grad()
    def _switch_generate(self, q, choose, max_rounds=4, max_new=48):
        """Генерация с ПЕРЕКЛЮЧЕНИЕМ LoRA на границах шагов (без слияния адаптеров).

        В каждый момент включена ровно одна ячейка. Модель пишет «Steps: A > B ...»;
        на границе шага (' >' или конец строки Steps) адресный запрос строится из
        вопроса + уже выписанных шагов, и включается следующая ячейка.
        choose(text_so_far, used) -> id ячейки (или None)."""
        tok, model = self.lm.tok, self.lm.model
        prompt = format_prompt(q["question"])
        used, gen_ids = [], []
        c = choose([], used)
        if c:
            used.append(c); self.bank.activate([c])
        rounds = 1
        for _ in range(max_new):
            ids = torch.tensor([tok(prompt, add_special_tokens=False)["input_ids"] + gen_ids], device=model.device)
            nxt = model(input_ids=ids).logits[0, -1].argmax().item()   # без кэша: после смены LoRA всё пересчитываем
            if nxt == tok.eos_token_id:
                break
            gen_ids.append(nxt)
            text = tok.decode(gen_ids)
            last = text.split("\n")[-1] if not text.endswith("\n") else text.rstrip("\n").split("\n")[-1]
            if last.startswith("Answer:") and text.endswith("\n"):
                break
            boundary = last.startswith("Steps:") and (text.endswith(" >") or text.endswith("\n"))
            if boundary and rounds < max_rounds:
                steps_line = [l for l in text.split("\n") if l.startswith("Steps:")][-1][len("Steps:"):]
                segs = [x.strip() for x in steps_line.split(">") if x.strip()]
                nc = choose(segs, used)
                if nc and nc != (used[-1] if used else None):
                    used.append(nc); self.bank.activate([nc]); rounds += 1
        self.bank.deactivate()
        g = tok.decode(gen_ids)
        n_prompt = len(tok(prompt, add_special_tokens=False)["input_ids"])
        return parse_answer(g), used, rounds, n_prompt, len(gen_ids), g

    def run(self, method, q):
        R = self.retr
        neg_ctx = q.get("distractors", [])          # для негативов «идеальный поиск» = только дистракторы
        gold = q["gold"] if q["gold"] else neg_ctx
        if method == "closed_book":
            p, pt, gt, raw = self._answer(q)
            return dict(pred=p, retrieved=[], calls=1, ptok=pt, gtok=gt, rounds=0, raw=raw)
        if method == "oracle_text":
            p, pt, gt, raw = self._answer(q, gold)
            return dict(pred=p, retrieved=list(q["gold"]), calls=1, ptok=pt, gtok=gt, rounds=1, raw=raw)
        if method.startswith("rag_") and method not in ("rag_iter", "rag_hybrid"):
            top = R[method.split("_")[1]].rank(q["question"])[:10]
            p, pt, gt, raw = self._answer(q, top)
            return dict(pred=p, retrieved=top, calls=1, ptok=pt, gtok=gt, rounds=1, raw=raw)
        if method == "rag_iter":
            got, texts = [], []
            for _ in range(4):
                query = q["question"] + " " + " ".join(texts)     # расширяем запрос найденным текстом
                c = next(i for i in R["bm25"].rank(query) if i not in got)
                got.append(c); texts.append(self.cell[c]["text"])
            p, pt, gt, raw = self._answer(q, got)
            return dict(pred=p, retrieved=got, calls=1, ptok=pt, gtok=gt, rounds=4, raw=raw)
        if method == "long_context":
            p, pt, gt, raw = self._answer(q, self.long_order)
            return dict(pred=p, retrieved=list(self.long_order), calls=1, ptok=pt, gtok=gt, rounds=1, raw=raw)
        # ---------------- LoRA-методы ----------------
        if method in ("oracle_lora_latent", "kv_lora_latent"):
            sel = gold if method.startswith("oracle") else R["bm25"].rank(q["question"])[:3]
            self.bank.activate(sel)
            p, pt, gt, raw = self._answer(q)
            self.bank.deactivate()
            return dict(pred=p, retrieved=list(sel), calls=1, ptok=pt, gtok=gt, rounds=1, raw=raw)
        if method in ("oracle_lora_decode", "kv_lora_decode"):
            sel = gold if method.startswith("oracle") else R["bm25"].rank(q["question"])[:4]
            notes, PT, GT = [], 0, 0
            for c in sel:
                n, pt, gt = self._decode(c); notes.append(n); PT += pt; GT += gt
            p, pt, gt, raw = self._answer(q, ctx_texts=notes or None)
            return dict(pred=p, retrieved=list(sel), calls=len(sel) + 1, ptok=PT + pt, gtok=GT + gt,
                        rounds=1, raw=raw, notes=notes)
        if method in getattr(self, "readers", {}):
            rd = self.readers[method]
            return rd.answer(q)
        if method == "rag_hybrid":
            top = self.addresser.candidates(q["question"], 1)[0][:10]
            p, pt, gt, raw = self._answer(q, top)
            return dict(pred=p, retrieved=top, calls=1, ptok=pt, gtok=gt, rounds=1, raw=raw)
        if method.endswith("_defer"):
            # порог отсрочки (как deferral radius в GRACE): если даже лучший адрес далёк
            # от запроса, память не включаем -> модель отвечает без неё ('unknown')
            base = method[:-len("_defer")]
            if R["bm25multi"].top_score(q["question"]) < self.defer_tau:
                p, pt, gt, raw = self._answer(q)
                return dict(pred=p, retrieved=[], calls=1, ptok=pt, gt=gt, gtok=gt, rounds=0, raw=raw)
            return self.run(base, q)
        if method in ("kv_lora_top1", "mr_lora_switch", "oracle_lora_switch",
                      "kv_lora_top1_multi", "mr_lora_switch_multi"):
            bm = R["bm25multi"] if method.endswith("_multi") else R["bm25"]
            if method.startswith("kv_lora_top1"):    # Static KV, один раунд, одна ячейка
                top = bm.rank(q["question"])[0]
                choose = lambda segs, used: top if not used else used[-1]
                mr = 1
            elif method.startswith("mr_lora_switch"):   # ИССЛЕДУЕМЫЙ: многораундовое чтение с переключением
                reweight = method.endswith("_multi")
                def choose(segs, used):
                    # повторный запрос: вопрос + шаги; в улучшенной версии последний шаг
                    # (только что «вспомненная» сущность) получает вес x3
                    extra = " ".join(segs) + (" " + (segs[-1] + " ") * 3 if reweight and segs else "")
                    return next(i for i in bm.rank(q["question"] + " " + extra) if i not in used)
                mr = 4
            else:                                   # идеальная адресация: золотые ячейки по порядку
                order = list(gold)
                def choose(segs, used):
                    return order[len(used)] if len(used) < len(order) else None
                mr = 4
            p, used, rounds, pt, gt, raw = self._switch_generate(q, choose, max_rounds=mr)
            return dict(pred=p, retrieved=used, calls=rounds, ptok=pt, gtok=gt, rounds=rounds, raw=raw)
        if method in ("mr_lora", "mr_lora_latent"):
            sel, notes, PT, GT = [], [], 0, 0
            for _ in range(4):
                # адресный запрос раунда = вопрос + всё, что уже «вспомнили»
                query = q["question"] + " " + " ".join(notes)
                c = next(i for i in R["bm25"].rank(query) if i not in sel)
                n, pt, gt = self._decode(c)
                sel.append(c); notes.append(n); PT += pt; GT += gt
            if method == "mr_lora":
                p, pt, gt, raw = self._answer(q, ctx_texts=notes)
            else:
                self.bank.activate(sel)
                p, pt, gt, raw = self._answer(q)
                self.bank.deactivate()
            return dict(pred=p, retrieved=sel, calls=5, ptok=PT + pt, gtok=GT + gt, rounds=4, raw=raw, notes=notes)
        raise ValueError(method)


# ---------------------------------------------------------------------------
# Агрегация
# ---------------------------------------------------------------------------
def group_key(q):
    if q["type"] == "multihop":
        return f"multihop_{q['hops']}"
    if q["type"] == "negative":
        return f"negative/{q['subtype']}"
    return q["type"]


def aggregate(rows):
    """rows: список (q, result, correct). Возвращает метрики по группам и общие."""
    groups = defaultdict(list)
    for q, r, ok in rows:
        groups[group_key(q)].append((q, r, ok))
        if q["type"] != "negative" and q.get("tpl_split"):
            groups[f"{q['type']}@{q['tpl_split']}"].append((q, r, ok))
        groups["ALL_POSITIVE" if q["gold"] else "ALL_NEGATIVE"].append((q, r, ok))
        groups["ALL"].append((q, r, ok))
    out = {}
    for g, items in sorted(groups.items()):
        answered = all(r.get("answered", True) for _, r, _ in items)
        m = {"n": len(items), "acc": round(sum(ok for _, _, ok in items) / len(items), 3) if answered else None}
        pos = [(q, r) for q, r, _ in items if q["gold"]]
        if pos:
            rec = [sum(x in set(r["retrieved"]) for x in q["gold"]) / len(q["gold"]) for q, r in pos]
            m["recall"] = round(statistics.mean(rec), 3)
            m["all_evidence"] = round(statistics.mean(float(v == 1.0) for v in rec), 3)
            m["abstain_on_positive"] = round(statistics.mean(
                float(normalize(r["pred"]) == UNKNOWN) for q, r in pos), 3) if answered else None
        m["prompt_tokens"] = round(statistics.mean(r["ptok"] for _, r, _ in items), 1)
        m["lm_calls"] = round(statistics.mean(r["calls"] for _, r, _ in items), 2)
        m["rounds"] = round(statistics.mean(r["rounds"] for _, r, _ in items), 2)
        m["sec"] = round(statistics.mean(r["sec"] for _, r, _ in items), 3)
        out[g] = m
    return out


def locality(lm, bank, probes, cell_ids, draws=3, k=3, seed=0):
    """Точность на посторонних вопросах (знания о мире) без памяти и при включённых
    случайных k ячейках. У хорошей памяти включение ячеек не портит остальные знания."""
    rng = random.Random(seed)
    base = [is_correct(parse_answer(lm.generate(p)[0]), [a]) for p, a in probes]
    with_mem = []
    for _ in range(draws):
        bank.activate(rng.sample(cell_ids, k))
        with_mem += [is_correct(parse_answer(lm.generate(p)[0]), [a]) for p, a in probes]
        bank.deactivate()
    return {"base_acc": round(sum(base) / len(base), 3),
            "acc_with_memory": round(sum(with_mem) / len(with_mem), 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="ckpt")
    ap.add_argument("--data", default="data")
    ap.add_argument("--out", default="results")
    ap.add_argument("--rank", type=int, default=4)
    ap.add_argument("--fewshot", action="store_true")
    ap.add_argument("--methods", default="closed_book,oracle_text,oracle_lora_latent,oracle_lora_switch,"
                    "kv_lora_latent,kv_lora_top1,kv_lora_top1_multi,kv_lora_top1_multi_defer,mr_lora_latent,"
                    "mr_lora_switch,mr_lora_switch_multi,mr_lora_switch_multi_defer,rag_bm25,rag_bm25multi,"
                    "rag_tfidf,rag_hidden,rag_iter,long_context,mr_lora")
    ap.add_argument("--limit", type=int, default=0, help="взять только первые N запросов (отладка)")
    ap.add_argument("--calib", default="", help="calib.json из calibrate.py (gate, tau_defer, tau_unlinked_used)")
    ap.add_argument("--defer_tau", type=float, default=float("-inf"),
                    help="порог BM25-score лучшего адреса для методов *_defer (калибровать на другом сиде)")
    ap.add_argument("--address_only", default="",
                    help="методы, для которых меряем только адресацию и стоимость (без генерации ответа)")
    args = ap.parse_args()
    torch.set_num_threads(2)
    os.makedirs(args.out, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if dev == "cuda" else torch.float32     # на GPU — bf16, на CPU — fp32
    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype).to(dev).eval()
    lm = LM(model, tok, fewshot=args.fewshot)
    cells = [json.loads(l) for l in open(f"{args.data}/cells.jsonl")]
    qs = [json.loads(l) for l in open(f"{args.data}/queries.jsonl")]
    if args.limit:
        rng = random.Random(0); rng.shuffle(qs); qs = qs[:args.limit]

    # ---- запись памяти (фаза «dreaming»): каждая ячейка -> свой LoRA
    bank = LoRABank(model, tok, rank=args.rank)
    bank_path = f"{args.out}/lora_bank.pt"
    if os.path.exists(bank_path):
        bank.load(bank_path)
    else:
        t0 = time.time()
        for i, c in enumerate(cells):
            bank.write_cell(c, seed=i)
            if i % 25 == 0:
                print(f"written {i+1}/{len(cells)} cells, {time.time()-t0:.0f}s", flush=True)
        bank.save(bank_path)
    # качество записи: видимый вопрос и декод заметки при включённой одной ячейке
    write_ok, note_ok = [], []
    for c in cells:
        bank.activate([c["id"]])
        q, a = c["write_qa"][0]
        write_ok.append(is_correct(parse_answer(lm.generate(format_prompt(q))[0]), c["aliases"]))
        note_ok.append(lm.generate(NOTE_PROMPT, use_prefix=False)[0].strip().split("\n")[0] == c["memory_note"])
        bank.deactivate()
    wl = list(bank.write_log.values())
    write_stats = {"cells": len(cells), "params_per_cell": bank.n_params_per_cell(),
                   "mean_write_steps": round(statistics.mean(w["steps"] for w in wl), 1),
                   "mean_write_seconds": round(statistics.mean(w["seconds"] for w in wl), 2),
                   "seen_question_acc_after_write": round(sum(write_ok) / len(write_ok), 3),
                   "memory_note_exact": round(sum(note_ok) / len(note_ok), 3)}
    print("write:", write_stats, flush=True)

    retr = {"bm25": Retriever(cells, "bm25"), "bm25multi": Retriever(cells, "bm25multi"),
            "tfidf": Retriever(cells, "tfidf"),
            "hidden": Retriever(cells, "hidden", lm)}
    long_order = [c["id"] for c in cells]
    random.Random(1).shuffle(long_order)
    runner = Runner(lm, bank, cells, retr, long_order)
    runner.defer_tau = args.defer_tau
    calib = json.load(open(args.calib)) if args.calib else {}
    if calib:
        runner.defer_tau = calib["tau_defer"]
    if any(m.startswith(("mrh", "kvh", "rag_hybrid")) for m in args.methods.split(",")):
        # гибридная адресация: классификатор отношений учится на ДРУГИХ мирах (seen-шаблоны)
        # + на видимых вопросах ячеек тестового мира (данные фазы записи)
        from address import EntityLinker, HybridAddresser
        from calibrate import train_classifier
        from reader import HybridReader
        world = json.load(open(f"{args.data}/world.json"))
        lk = EntityLinker(world)
        clf = train_classifier(test_cells=cells, test_linker=lk)
        runner.addresser = HybridAddresser(world, cells, clf, retr["bm25multi"], gate=calib.get("gate", 0.3))
        tau_u = calib.get("tau_unlinked_used", float("inf"))
        mk = lambda **kw: HybridReader(lm, bank, runner.addresser, world, tau_unlinked=tau_u, **kw)
        runner.readers = {
            "mrh": mk(verify=False, rescue=False, cascade=False),
            "mrh_verify": mk(verify=True, rescue=True, cascade=True),
            "mrh_verify_norescue": mk(verify=True, rescue=False, cascade=True),
            "mrh_verify_keepattr": mk(verify=True, rescue=True, cascade=True, attr_mode="keep"),
            "kvh_verify": mk(verify=True, rescue=True, cascade=True, switch=False, max_rounds=1),
            # финальный комбинированный метод: проверка кандидатов + каскад + порог правдоподобия
            # запасных кандидатов; спасательная проверка выключена (на позитивах не помогла)
            "mrh_final": mk(verify=True, rescue=False, cascade=True, p_floor=calib.get("p_floor", 0.0)),
            "kvh_final": mk(verify=True, rescue=False, cascade=True, switch=False, max_rounds=1,
                            p_floor=calib.get("p_floor", 0.0)),
        }

    summary = {"write": write_stats}
    addr_only = set(filter(None, args.address_only.split(",")))
    summary["address_only_methods"] = sorted(addr_only)
    for method in args.methods.split(","):
        runner.no_answer = method in addr_only
        t_m = time.time()
        rows = []
        with open(f"{args.out}/raw_{method}.jsonl", "w") as f:
            for q in qs:
                t0 = time.time()
                r = runner.run(method, q)
                r["sec"] = time.time() - t0
                r["answered"] = not runner.no_answer
                ok = is_correct(r["pred"], q["aliases"]) if r["answered"] else False
                rows.append((q, r, ok))
                f.write(json.dumps({"id": q["id"], "type": q["type"], "subtype": q["subtype"],
                                    "question": q["question"], "answer": q["answer"], "ok": ok,
                                    **r}, ensure_ascii=False) + "\n")
        summary[method] = aggregate(rows)
        a = summary[method]
        print(f"{method:20s} ALL={a['ALL']['acc']} POS={a['ALL_POSITIVE']['acc']} NEG={a['ALL_NEGATIVE']['acc']} "
              f"R={a['ALL_POSITIVE'].get('recall')} ({time.time()-t_m:.0f}s)", flush=True)
        json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=1)

    # ---- локальность: посторонние знания при включённых LoRA
    from pretrain import wk_examples
    _, wk_qa = wk_examples()
    probes = [(p, t.split("Answer:")[-1].strip()) for p, t in random.Random(3).sample(wk_qa, 120)]
    loc1 = locality(lm, bank, probes, [c["id"] for c in cells], k=1)
    loc3 = locality(lm, bank, probes, [c["id"] for c in cells], k=3)
    summary["locality"] = {"base_acc": loc1["base_acc"],
                           "acc_with_random_1_cell": loc1["acc_with_memory"],
                           "acc_with_random_3_cells_merged": loc3["acc_with_memory"]}
    print("locality:", summary["locality"], flush=True)
    json.dump(summary, open(f"{args.out}/summary.json", "w"), indent=1)


if __name__ == "__main__":
    main()
