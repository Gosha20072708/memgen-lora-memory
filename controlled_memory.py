"""Matched content backends for the existing HybridReader.

The production controller sees only the question. Gold data is confined to
diagnostic wrappers in the experiment runner, never this reader.
"""
import copy
import time
from collections import Counter

import torch

from reader import HybridReader


class TextOnlyBank:
    """No parametric bank is attached to a changed backbone in a text-only probe."""

    write_log = {}

    def activate(self, cell_ids):
        raise RuntimeError("No LoRA bank is attached to this text-only experiment")

    def deactivate(self):
        pass

    def n_params_per_cell(self):
        return 0


class RankedAddresser:
    """Change candidate ordering while retaining identical metadata and guards."""

    def __init__(self, base, ranking="hybrid"):
        self.base = base
        self.ranking = ranking
        self.cell, self.lk = base.cell, base.lk
        self.events = []
        self.seconds = 0.0

    def candidates(self, question, hop=1, step=None, used=()):
        start = time.perf_counter()
        ranked, info = self.base.candidates(question, hop, step, used)
        if self.ranking == "bm25":
            query = question + (" " + step if step else "")
            ranked = [cid for cid in self.base.bm.rank(query) if cid not in used]
        self.seconds += time.perf_counter() - start
        self.events.append(dict(hop=hop, step=step, candidates=ranked[:10],
                                entity=info.get("entity"), how=info.get("how")))
        return ranked, info


class OracleAddresser(RankedAddresser):
    """Diagnostic-only routing; must never be used for normal inference."""

    def __init__(self, base):
        super().__init__(base)
        self.gold_path = []

    def candidates(self, question, hop=1, step=None, used=()):
        ranked, info = super().candidates(question, hop, step, used)
        if hop <= len(self.gold_path):
            cid = self.gold_path[hop - 1]
            relation = self.cell[cid]["rel"]
            info = copy.deepcopy(info)
            info.update(linked=True, entity=self.cell[cid]["s"], how="oracle",
                        top_rel=relation, top_rel_exists=True, top_cell=cid, p_top=1.0,
                        p={key: float(key == relation) for key in set(info.get("p", {})) | {relation}})
            ranked = [cid] + [item for item in ranked if item != cid]
            self.events[-1]["candidates"] = ranked[:10]
            self.events[-1]["diagnostic"] = "oracle_route"
        return ranked, info


class ControlledReader(HybridReader):
    """Use exactly the old controller, varying only the active content backend."""

    def __init__(self, *args, content="lora", **kwargs):
        if content not in {"lora", "text", "both"}:
            raise ValueError(content)
        super().__init__(*args, **kwargs)
        self.content = content
        self.current_cell = None
        self.metrics = Counter()
        self.attempts = []

    @torch.no_grad()
    def _segment(self, ids, budget):
        prefix = []
        if self.current_cell is not None and self.content in {"text", "both"}:
            text = self.ad.cell[self.current_cell]["text"]
            prefix = self.tok(f"Context:\n- {text}\n", add_special_tokens=False)["input_ids"]
        start = time.perf_counter()
        tokens, text = super()._segment(prefix + ids, budget)
        self.metrics["generated_tokens_all_attempts"] += len(tokens)
        self.metrics["segment_input_positions"] += len(prefix) + len(ids)
        self.attempts.append(dict(cell=self.current_cell, raw=text, generated_tokens=len(tokens),
                                  context_tokens=len(prefix), seconds=time.perf_counter() - start))
        return tokens, text

    def answer(self, q):
        # The inherited reader consumes only question. Do not expose gold metadata.
        if set(q) != {"question"}:
            raise ValueError("ControlledReader accepts only {'question': ...}; attach labels after inference")
        self.metrics = Counter({key:0 for key in ["generated_tokens_all_attempts","segment_input_positions",
                                                "cell_activations","forward_calls","input_positions"]})
        self.attempts = []
        self.ad.events = []
        self.ad.seconds = 0.0
        self.current_cell = None
        activate = self.bank.activate
        deactivate = self.bank.deactivate
        forward = self.model.forward

        def activate_content(cell_ids):
            self.current_cell = cell_ids[0] if cell_ids else None
            self.metrics["cell_activations"] += len(cell_ids)
            if self.content == "text":
                deactivate()
            else:
                activate(cell_ids)

        def clear_content():
            self.current_cell = None
            deactivate()

        def counted_forward(*args, **kwargs):
            ids = kwargs.get("input_ids", args[0] if args else None)
            self.metrics["forward_calls"] += 1
            if ids is not None:
                self.metrics["input_positions"] += ids.numel()
            return forward(*args, **kwargs)

        self.bank.activate = activate_content
        self.bank.deactivate = clear_content
        self.model.forward = counted_forward
        start = time.perf_counter()
        cpu_start = time.process_time()
        try:
            result = super().answer(q)
        finally:
            self.bank.activate = activate
            self.bank.deactivate = deactivate
            self.model.forward = forward
            deactivate()
        result.update(seconds=time.perf_counter() - start, cpu_seconds=time.process_time() - cpu_start, address_seconds=self.ad.seconds,
                      attempts=self.attempts, routing=self.ad.events, **self.metrics)
        return result
