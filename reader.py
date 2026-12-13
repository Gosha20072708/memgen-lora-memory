"""
reader.py — комбинированный метод чтения памяти:
  переключение LoRA (в каждый момент включена ОДНА ячейка, без слияния)
  + многораундовое чтение (шаг цепочки -> новый адресный запрос)
  + гибридная адресация (address.HybridAddresser)
  + проверка кандидатов (generate-and-verify) и каскад проверок перед отказом.

Как идёт ответ на вопрос:
  раунд 1: адресатор даёт упорядоченных кандидатов. Если сущность не найдена И
           лучший BM25-score ниже порога — сразу 'unknown' (память не включаем).
  для кандидата: включаем его LoRA и генерируем один СЕГМЕНТ: 'Steps: A >' /
           'Steps: A\\n' / 'Answer: X\\n'. Если ячейка ответила 'Answer: unknown',
           значит вопрос не про неё (она этому обучена при записи v2) — пробуем
           следующего кандидата (до K).
  все K воздержались: прежде чем отказаться, «спасательная» проверка — если сущность
           найдена точно, классификатор уверен (p >= 0.5) и такое отношение у
           сущности ЕСТЬ, задаём ячейке канонический видимый вопрос; её ответ
           вставляем шагом 'Steps: значение' и продолжаем. Иначе — 'unknown'.
  граница шага: выписанный шаг связываем с сущностью; если это сущность —
           следующий раунд адресации (номер шага +1); если атрибут (город,
           диета, версия) — оставляем текущую ячейку, ответ даст базовая модель.
"""
import torch

from generator import cap, ref
from lm_format import format_prompt, parse_answer
from templates import REL


class HybridReader:
    def __init__(self, lm, bank, addresser, world, tau_unlinked=float("inf"), K=3, verify=True,
                 rescue=True, switch=True, cascade=True, max_rounds=4, max_new=48, attr_mode="base",
                 p_floor=0.0):
        """attr_mode — что делать после шага-атрибута (город/диета/версия), когда ответ
        требует знания о мире: 'base' — выключить LoRA, ответ даёт базовая модель по
        выписанному шагу; 'keep' — оставить ячейку включённой."""
        self.attr_mode = attr_mode
        # p_floor — проверка правдоподобия: запасного кандидата (2-го, 3-го) пробуем,
        # только если классификатор даёт его отношению p >= p_floor. Иначе при
        # отсутствующем факте перебор находит «соседнюю» ячейку той же сущности,
        # и она отвечает не на тот вопрос. Порог подбирается на dev-мире (calibrate.py).
        self.p_floor = p_floor
        self.lm, self.bank, self.ad, self.world = lm, bank, addresser, world
        self.tau, self.K, self.verify, self.rescue = tau_unlinked, K, verify, rescue
        self.switch, self.cascade, self.max_rounds, self.max_new = switch, cascade, max_rounds, max_new
        self.tok, self.model = lm.tok, lm.model

    @torch.no_grad()
    def _segment(self, ids, budget):
        """Жадно генерирует один сегмент до границы: ' >' внутри Steps, конец строки или eos."""
        tok, model = self.tok, self.model
        out = []
        for _ in range(budget):
            x = torch.tensor([ids + out], device=model.device)
            nxt = model(input_ids=x).logits[0, -1].argmax().item()
            if nxt == tok.eos_token_id:
                break
            out.append(nxt)
            t = tok.decode(out)
            # граница шага — только если после предыдущего '>' (или 'Steps:') есть непустой текст
            body = t[:-2].split(">")[-1].replace("Steps:", "").strip() if t.endswith(" >") else ""
            if t.endswith("\n") or (t.endswith(" >") and body and not t.lstrip().startswith("Answer:")):
                break
        return out, tok.decode(out)

    def _canonical(self, eid, rel):
        """Канонический ВИДИМЫЙ вопрос к ячейке (для спасательной проверки)."""
        x = ref(self.world, eid) if eid != "USER" else ""
        return cap(REL[rel]["q_seen"][0].format(x=x))

    def answer(self, q):
        tok = self.tok
        prompt = format_prompt(q["question"])
        p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
        gen, used, trace = [], [], []
        calls, hop = 0, 1
        cands, info = self.ad.candidates(q["question"], 1)
        # --- каскад, проверка 1: ни сущности, ни лексического совпадения -> отказ без памяти
        if self.cascade and not info["linked"] and info["bm_top"] < self.tau:
            return dict(pred="unknown", retrieved=[], calls=0, ptok=len(p_ids), gtok=0, rounds=0,
                        raw="Answer: unknown", trace=["reject:unlinked_low_bm25"])
        current, rescued = None, False
        while len(gen) < self.max_new:
            seg = None
            k = self.K if self.verify else 1
            pool = cands[:k]
            if self.p_floor > 0 and info.get("linked") and info.get("p"):
                pool = [c for j, c in enumerate(pool) if c is None or j == 0
                        or info["p"].get(self.ad.cell[c]["rel"], 0.0) >= self.p_floor]
            for c in pool:
                if c is None:
                    self.bank.deactivate()            # ответ без памяти (после шага-атрибута)
                else:
                    self.bank.activate([c])
                calls += 1
                s_ids, s_txt = self._segment(p_ids + gen, self.max_new - len(gen))
                if self.verify and s_txt.strip().lower().startswith("answer: unknown"):
                    trace.append(f"abstain:{c}")              # ячейка «не про это» — следующий кандидат
                    continue
                seg = (c, s_ids, s_txt); break
            if seg is None:
                # --- каскад, проверка 2 (спасение, не более одного раза): прежде чем отказаться
                if (self.rescue and not rescued and hop == 1 and info.get("how") == "exact"
                        and info.get("p_top", 0) >= 0.5 and info.get("top_rel_exists") and info.get("top_cell")):
                    rescued = True
                    c = info["top_cell"]
                    self.bank.activate([c]); calls += 1
                    cq = tok(format_prompt(self._canonical(info["entity"], info["top_rel"])),
                             add_special_tokens=False)["input_ids"]
                    _, v_txt = self._segment(cq, 16)
                    v = parse_answer(v_txt)
                    if v and v.lower() != "unknown" and "Steps:" not in tok.decode(gen):
                        trace.append(f"rescue:{c}")
                        # значение из ячейки вставляем шагом и идём по общему пути (ниже)
                        st = f"Steps: {v}\n"
                        seg = (c, tok(st, add_special_tokens=False)["input_ids"], st)
                if seg is None:
                    trace.append("reject:all_abstained")
                    gen += tok("Answer: unknown\n", add_special_tokens=False)["input_ids"]
                    break
            c, s_ids, s_txt = seg
            if c is not None and c not in used:
                used.append(c)
            current = c if c is not None else current
            gen += s_ids
            text = tok.decode(gen)
            last_line = text.rstrip("\n").split("\n")[-1]
            if last_line.startswith("Answer:") or not s_ids:
                break
            # --- граница шага цепочки: следующий раунд адресации
            steps = [x.strip() for x in text.split("Steps:")[-1].split("\n")[0].split(">") if x.strip()]
            cur_subj = self.ad.cell[current]["s"] if current else None
            if self.switch and steps and len(used) < self.max_rounds:
                eid = self.ad.lk.link_step(steps[-1])
                if eid is not None and eid != cur_subj and not text.endswith(" >\n"):
                    hop += 1
                    cands, info = self.ad.candidates(q["question"], hop, steps[-1], used)
                    trace.append(f"hop{hop}:{eid}")
                    if not cands:
                        cands = [current]
                    continue
            # шаг-атрибут (или цепочка исчерпана): ответ под той же ячейкой или без памяти
            ends_line = text.endswith("\n")
            attr = steps and self.ad.lk.link_step(steps[-1]) is None
            cands = [None] if (self.attr_mode == "base" and ends_line and attr) else [current]
        self.bank.deactivate()
        g = tok.decode(gen)
        return dict(pred=parse_answer(g), retrieved=used, calls=calls, ptok=len(p_ids), gtok=len(gen),
                    rounds=len(used), raw=g, trace=trace)
