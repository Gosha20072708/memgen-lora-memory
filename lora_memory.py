"""
lora_memory.py — параметрическая память «ячейка = LoRA-адаптер».

Устройство (минимальная версия для пилота):
  * В каждый целевой Linear-слой модели (по умолчанию MLP: gate/up/down_proj —
    у Llama и Qwen они называются одинаково) вставляется обёртка MultiLoRALinear.
    Базовые веса заморожены. Обёртка умеет одновременно применять ЛЮБОЙ набор
    адаптеров: y = W x + sum_i B_i A_i x. Так «чтение k ячеек» = включить k
    адаптеров (это и есть слияние LoRA, как в Parametric RAG).
  * write_cell(): «запись» факта — обучаем только A,B этой ячейки на
    перефразировках утверждения, QA-парах с видимыми шаблонами и на подсказке
    'Memory note:' -> канонический текст (чтобы содержимое можно было декодировать).
  * Адресация вынесена в отдельный класс Addresser (статические ключи ячеек).
"""
import time

import torch
import torch.nn as nn

TARGETS = ("gate_proj", "up_proj", "down_proj")
NOTE_PROMPT = "Memory note:\n"


class MultiLoRALinear(nn.Module):
    """Обёртка над замороженным nn.Linear, применяющая список активных LoRA."""

    def __init__(self, base: nn.Linear):
        super().__init__()
        self.base = base
        self.active = []          # список пар (A, B): A [r, in], B [out, r]

    def forward(self, x):
        y = self.base(x)
        for A, B in self.active:
            # низкоранговая добавка конкретной ячейки; A,B хранятся в fp32,
            # приводим к типу активаций (на GPU модель обычно в bf16)
            y = y + (x @ A.t().to(x.dtype)) @ B.t().to(x.dtype)
        return y


def inject(model, targets=TARGETS):
    """Заменяет целевые Linear на MultiLoRALinear. Возвращает {имя: обёртка}."""
    for p in model.parameters():
        p.requires_grad_(False)             # базовую модель не трогаем
    wrapped = {}
    for name, mod in list(model.named_modules()):
        for child_name, child in list(mod.named_children()):
            if child_name in targets and isinstance(child, nn.Linear):
                w = MultiLoRALinear(child)
                setattr(mod, child_name, w)
                wrapped[f"{name}.{child_name}"] = w
    return wrapped


class LoRABank:
    """Хранилище адаптеров всех ячеек + включение/выключение."""

    def __init__(self, model, tok, rank=4, write_mode="v2", locality_probes=None):
        """write_mode:
             'v1' — как в первом пилоте: утверждения + видимые QA + memory note;
             'v2' — плюс «посторонние» вопросы -> 'unknown' (ячейка учится НЕ отвечать
                    чужим вопросам), шаги 'Steps: значение' для мостиков/цепочек и
                    вопросы на сохранение посторонних знаний (ответ = ответ базовой модели).
           locality_probes — список (prompt, target) для v2: target заранее посчитан
           базовой моделью без памяти (самодистилляция, чтобы LoRA не портила остальное)."""
        self.model, self.tok, self.rank = model, tok, rank
        self.write_mode = write_mode
        self.locality_probes = locality_probes or []
        self.wrapped = inject(model)
        self.cells = {}                      # cell_id -> {module_name: (A, B)}
        self.write_log = {}                  # cell_id -> {steps, loss, seconds}

    # ---------- активация ----------
    def activate(self, cell_ids):
        """Включает адаптеры перечисленных ячеек (остальные выключаются)."""
        for name, w in self.wrapped.items():
            w.active = [self.cells[c][name] for c in cell_ids if c in self.cells]

    def deactivate(self):
        for w in self.wrapped.values():
            w.active = []

    # ---------- запись ----------
    def _examples(self, cell, seed=0):
        """Обучающие тройки (prompt, target, ставить ли eos) для записи ячейки."""
        ex = [("", t, True) for t in cell["write_texts"]]                       # утверждения
        ex += [(f"Question: {q}\n", f"Answer: {a}", True) for q, a in cell["write_qa"]]   # видимые QA
        ex += [(NOTE_PROMPT, cell["memory_note"], True)]                       # декодирование содержимого
        if self.write_mode == "v2":
            # посторонние вопросы: под этой LoRA правильный ответ — 'unknown'
            ex += [(f"Question: {q}\n", f"Answer: {a}", True) for q, a in cell.get("write_neg", [])]
            # шаг рассуждения: учим выписывать факт как шаг (без eos и без ответа —
            # ответ дальше даёт базовая модель или следующая ячейка)
            ex += [(f"Question: {q}\n", f"{st}\n", False) for q, st in cell.get("write_steps", [])]
            # сохранение посторонних знаний: 3 случайных вопроса с ответом базовой модели
            if self.locality_probes:
                import random as _r
                for p, t in _r.Random(seed).sample(self.locality_probes, min(3, len(self.locality_probes))):
                    ex.append((p, t, True))
        return ex

    def _batch(self, ex):
        tok = self.tok
        rows = []
        for p, t, eos in ex:
            pi = tok(p, add_special_tokens=False)["input_ids"] if p else []
            ti = tok(t, add_special_tokens=False)["input_ids"] + ([tok.eos_token_id] if eos else [])
            rows.append((pi + ti, [-100] * len(pi) + ti))
        L = max(len(x) for x, _ in rows)
        ids = torch.full((len(rows), L), tok.pad_token_id)
        lab = torch.full((len(rows), L), -100)
        att = torch.zeros((len(rows), L), dtype=torch.long)
        for i, (x, y) in enumerate(rows):
            ids[i, :len(x)] = torch.tensor(x); lab[i, :len(y)] = torch.tensor(y); att[i, :len(x)] = 1
        return ids, att, lab

    def write_cell(self, cell, max_steps=80, lr=5e-3, stop_loss=0.03, seed=0):
        """Обучает адаптер одной ячейки. Возвращает лог записи."""
        g = torch.Generator().manual_seed(seed)
        dev = next(self.model.parameters()).device
        params = {}
        for name, w in self.wrapped.items():
            A = (torch.randn(self.rank, w.base.in_features, generator=g) / w.base.in_features ** 0.5).to(dev).requires_grad_()
            B = torch.zeros(w.base.out_features, self.rank, device=dev, requires_grad=True)   # B=0 => старт с нулевой добавки
            params[name] = (A, B)
            w.active = [(A, B)]
        opt = torch.optim.Adam([t for ab in params.values() for t in ab], lr=lr)
        ids, att, lab = (t.to(dev) for t in self._batch(self._examples(cell, seed)))
        t0 = time.time()
        self.model.train()
        for step in range(1, max_steps + 1):
            loss = self.model(input_ids=ids, attention_mask=att, labels=lab).loss
            loss.backward(); opt.step(); opt.zero_grad()
            if loss.item() < stop_loss:
                break
        self.model.eval()
        self.cells[cell["id"]] = {n: (A.detach(), B.detach()) for n, (A, B) in params.items()}
        self.deactivate()
        log = {"steps": step, "loss": round(loss.item(), 4), "seconds": round(time.time() - t0, 2)}
        self.write_log[cell["id"]] = log
        return log

    def n_params_per_cell(self):
        any_cell = next(iter(self.cells.values()))
        return sum(A.numel() + B.numel() for A, B in any_cell.values())

    def save(self, path):
        torch.save({"rank": self.rank, "cells": self.cells, "write_log": self.write_log,
                    "write_mode": self.write_mode}, path)

    def load(self, path):
        d = torch.load(path)
        self.rank, self.cells, self.write_log = d["rank"], d["cells"], d["write_log"]
        self.write_mode = d.get("write_mode", "v1")
