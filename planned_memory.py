"""Exploratory typed controller: learned read horizon, canonical cell access.

This is a distinct controller ablation, not part of the frozen HybridReader
content comparison. It assumes the existing functional entity/relation schema.
"""
import time

import numpy as np
from scipy.sparse import hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

from generator import cap,ref
from lm_format import format_prompt,parse_answer
from templates import REL


def train_planner():
    import generator
    excluded=[7,8,17,31]
    forbidden=[e["name"] for seed in excluded for e in generator.build_world(seed)["entities"].values()]
    train=[generator.build_dataset(seed,forbidden_names=forbidden) for seed in range(4001,4041)]
    return ReadPlanClassifier().fit(train)


class ReadPlanClassifier:
    def fit(self,datasets):
        from address import EntityLinker
        texts,labels=[],[]
        for world,cells,docs,queries,stats in datasets:
            linker=EntityLinker(world)
            for q in queries:
                if not q["gold"] or q.get("tpl_split")!="seen":continue
                bridge=q["type"] in {"bridge_named","indirect_persona","multihop_bridge"}
                texts.append(linker.mask(q["question"]))
                labels.append(f"{len(q['gold'])}:{int(bridge)}")
        self.word=TfidfVectorizer(ngram_range=(1,2),sublinear_tf=False,norm=None)
        self.char=TfidfVectorizer(analyzer="char_wb",ngram_range=(2,5),sublinear_tf=False)
        X=hstack([self.word.fit_transform(texts),self.char.fit_transform(texts)]).tocsr()
        self.clf=LogisticRegression(C=10,max_iter=2000).fit(X,labels)
        return self

    def predict(self,masked):
        X=hstack([self.word.transform([masked]),self.char.transform([masked])]).tocsr()
        probabilities=self.clf.predict_proba(X)[0]
        index=int(np.argmax(probabilities))
        hops,bridge=self.clf.classes_[index].split(":")
        return int(hops),bool(int(bridge)),float(probabilities[index])


class PlannedReader:
    def __init__(self,lm,bank,address,world,planner,content="lora"):
        self.lm,self.bank,self.ad,self.world,self.planner=lm,bank,address,world,planner
        if content not in {"lora","text","both","kv"}:raise ValueError(content)
        self.content=content

    def answer(self,q):
        if set(q)!={"question"}:raise ValueError("Only question is accepted at inference")
        start=time.perf_counter()
        cpu_start=time.process_time()
        question=q["question"]
        hops,bridge,confidence=self.planner.predict(self.ad.lk.mask(question))
        used,values,attempts,trace=[],[],[],[]
        self.ad.events=[];self.ad.seconds=0.0
        counts=dict(forward_calls=0,input_positions=0,generated_tokens_all_attempts=0,
                    cell_activations=0,segment_input_positions=0)
        forward=self.lm.model.forward
        def counted(*args,**kwargs):
            ids=kwargs.get("input_ids",args[0] if args else None)
            counts["forward_calls"]+=1
            if ids is not None:counts["input_positions"]+=ids.numel()
            return forward(*args,**kwargs)
        self.lm.model.forward=counted
        def result(pred):
            return dict(pred=pred,raw="Steps: "+" > ".join(values)+"\nAnswer: "+pred,retrieved=used,
                        attempts=attempts,routing=self.ad.events,trace=trace,seconds=time.perf_counter()-start,
                        cpu_seconds=time.process_time()-cpu_start,
                        address_seconds=self.ad.seconds,plan=dict(hops=hops,bridge=bridge,p=confidence),**counts)
        try:
            for hop in range(1,hops+1):
                candidates,info=self.ad.candidates(question,hop,values[-1] if values else None,used)
                # Canonical access needs a bound subject. Fuzzy-only identities are
                # deferred; this assumption must be tested separately on typo positives.
                if not info.get("linked") or info.get("how")=="fuzzy":
                    trace.append("reject:unbound_identity");return result("unknown")
                if not info.get("top_rel_exists",True):
                    trace.append("reject:missing_relation");return result("unknown")
                candidates=[cid for cid in candidates if self.ad.cell[cid]["s"]==info["entity"]]
                if not candidates:return result("unknown")
                cid=candidates[0]
                c=self.ad.cell[cid]
                x=ref(self.world,c["s"]) if c["s"]!="USER" else ""
                canonical=cap(REL[c["rel"]]["q_seen"][0].format(x=x))
                if self.content in {"text","kv"}:self.bank.deactivate()
                else:self.bank.activate([cid])
                counts["cell_activations"]+=1
                if self.content=="kv":
                    # A structured memory baseline: this value belongs to the
                    # selected record, never to the evaluation question/label.
                    value=c["answer"]
                    raw="Stored value: "+value
                    pt=gt=0
                else:
                    context=[c["text"]] if self.content in {"text","both"} else None
                    raw,pt,gt=self.lm.generate(format_prompt(canonical,context))
                    value=parse_answer(raw)
                counts["segment_input_positions"]+=pt
                counts["generated_tokens_all_attempts"]+=gt
                attempts.append(dict(cell=cid,question=canonical,raw=raw))
                self.bank.deactivate()
                if not value or value.strip().lower()=="unknown":return result("unknown")
                used.append(cid);values.append(value)
                if hop<hops and self.ad.lk.link_step(value) is None:
                    trace.append("reject:invalid_transition");return result("unknown")
            if bridge:
                prefix="Steps: "+" > ".join(values)+"\n"
                raw,pt,gt=self.lm.generate(format_prompt(question)+prefix)
                counts["segment_input_positions"]+=pt
                counts["generated_tokens_all_attempts"]+=gt
                attempts.append(dict(cell=None,raw=raw))
                return result(parse_answer(raw))
            return result(values[-1])
        finally:
            self.bank.deactivate()
            self.lm.model.forward=forward
