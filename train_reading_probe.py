"""A bounded CPU training probe for generic single-cell reading and continuation.

This changes a COPY of the backbone. Its checkpoint is incompatible with the old
LoRA bank until that bank is rewritten. Dev selects the checkpoint, not test 7.
"""
import argparse
import json
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE","1")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

import generator
from lm_format import format_prompt, normalize
from pretrain import collate

ROOT=Path(__file__).resolve().parent


def examples(dataset,seen_only=False):
    world,cells,_,queries,_=dataset
    by_id={c["id"]:c for c in cells}
    output=[]
    rng=random.Random(world["seed"]+991)
    for q in queries:
        if seen_only and q.get("tpl_split")!="seen":continue
        if not q["gold"]:
            cid=(q.get("distractors") or [rng.choice(cells)["id"]])[0]
            output.append((format_prompt(q["question"],[by_id[cid]["text"]]),"Answer: unknown",True,"negative"))
            continue
        history=""
        length=len(q["gold"])
        bridge=q["type"] in {"bridge_named","indirect_persona","multihop_bridge"}
        for index,cid in enumerate(q["gold"]):
            c=by_id[cid]
            prompt=format_prompt(q["question"],[c["text"]])+history
            terminal=(index==length-1 and not bridge)
            if terminal:
                target="Answer: "+q["answer"]
                output.append((prompt,target,True,"answer"))
            else:
                value=("Python "+c["answer"]) if c["rel"]=="user.python" else c["answer"]
                last_step=index==length-1 if bridge else index==length-2
                target=("Steps: " if not history else " ")+value+("\n" if last_step else " >")
                output.append((prompt,target,False,"step"))
                history+=target
        if bridge:
            output.append((format_prompt(q["question"])+history,"Answer: "+q["answer"],True,"bridge"))
        # Train rejection of an irrelevant fact separately from absence of a fact.
        wrong=[c for c in cells if c["id"] not in q["gold"] and c["s"]==by_id[q["gold"][0]]["s"]]
        if wrong and rng.random()<0.35:
            output.append((format_prompt(q["question"],[rng.choice(wrong)["text"]]),"Answer: unknown",True,"irrelevant"))
    return output


def encode(tok,row):
    prompt,target,eos,kind=row
    p=tok(prompt,add_special_tokens=False)["input_ids"]
    t=tok(target,add_special_tokens=False)["input_ids"]+([tok.eos_token_id] if eos else [])
    return p+t,[-100]*len(p)+t


@torch.no_grad()
def generate_segment(model,tok,prompt,limit=32):
    ids=tok(prompt,add_special_tokens=False)["input_ids"]
    result=model(input_ids=torch.tensor([ids]),use_cache=True)
    past=result.past_key_values
    next_token=result.logits[0,-1].argmax().item()
    output=[]
    for _ in range(limit):
        if next_token==tok.eos_token_id:break
        output.append(next_token)
        text=tok.decode(output)
        if text.endswith("\n") or (text.endswith(" >") and text[:-2].replace("Steps:","").strip()):break
        result=model(input_ids=torch.tensor([[next_token]]),past_key_values=past,use_cache=True)
        past=result.past_key_values
        next_token=result.logits[0,-1].argmax().item()
    return tok.decode(output)


@torch.no_grad()
def validate(model,tok,rows,encoded):
    model.eval()
    groups=defaultdict(list)
    predictions=[]
    for prompt,target,eos,kind in rows:
        pred=generate_segment(model,tok,prompt)
        correct=normalize(pred)==normalize(target)
        groups[kind].append(correct)
        predictions.append(dict(kind=kind,ok=correct,pred=pred,target=target))
    losses=[]
    for offset in range(0,len(encoded),16):
        ids,attention,labels=collate(tok,encoded[offset:offset+16])
        losses.append(model(input_ids=ids,attention_mask=attention,labels=labels).loss.item())
    return dict(n=len(rows),accuracy=sum(r["ok"] for r in predictions)/len(rows),
                loss=sum(losses)/len(losses),by_kind={k:dict(n=len(v),accuracy=sum(v)/len(v)) for k,v in groups.items()},
                predictions=predictions)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",default="ckpt_final")
    parser.add_argument("--out",default="runs/reading_probe")
    parser.add_argument("--steps",type=int,default=512)
    args=parser.parse_args()
    output=ROOT/args.out;output.mkdir(parents=True,exist_ok=True)
    rng=random.Random(42);torch.manual_seed(42);torch.set_num_threads(2)
    start=time.perf_counter()
    eval_seeds=[7,8,17,31]
    evaluated={seed:generator.build_dataset(seed,cue_filter=False) for seed in eval_seeds}
    forbidden=[e["name"] for dataset in evaluated.values() for e in dataset[0]["entities"].values()]
    train=[];train_names=set()
    for seed in range(5001,5013):
        dataset=generator.build_dataset(seed,cue_filter=False,forbidden_names=forbidden)
        train_names.update(e["name"] for e in dataset[0]["entities"].values() if e["type"]!="user")
        train.extend(examples(dataset,seen_only=True))
    assert not train_names.intersection(name for name in forbidden if name!="me")
    dev=examples(evaluated[8],seen_only=True)
    # Equal-sized strata keep easy unknown examples from dominating selection.
    by_kind=defaultdict(list)
    for row in dev:by_kind[row[3]].append(row)
    dev=[row for kind in sorted(by_kind) for row in random.Random(190+len(kind)).sample(by_kind[kind],min(24,len(by_kind[kind])))]
    tok=AutoTokenizer.from_pretrained(str(ROOT/args.model),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/args.model),local_files_only=True)
    encoded=[encode(tok,row) for row in train]
    dev_encoded=[encode(tok,row) for row in dev]
    setup=time.perf_counter()-start
    manifest=dict(train_seeds=list(range(5001,5013)),dev_seed=8,test_seeds=[7,17,31],
                  train_examples=len(train),dev_examples=len(dev),train_kinds=dict(Counter(r[3] for r in train)),
                  test_name_overlap=0,steps=args.steps,batch_size=16,learning_rate=0.0002,seed=42,
                  base_model=str(args.model),setup_seconds=setup,
                  warning="New backbone: old per-fact LoRA bank must not be used without rewriting.")
    (output/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print("TRAINING_PROTOCOL",json.dumps(manifest),flush=True)
    baseline=validate(model,tok,dev,dev_encoded)
    history=[dict(step=0,training_seconds=0.0,**baseline)]
    print("DEV",0,json.dumps({k:v for k,v in baseline.items() if k!="predictions"}),flush=True)
    best=(baseline["accuracy"],-baseline["loss"])
    best_step=0
    model.save_pretrained(output/"best_model");tok.save_pretrained(output/"best_model")
    optimizer=torch.optim.AdamW(model.parameters(),lr=0.0002,weight_decay=0.01)
    train_seconds=0.0
    for step in range(1,args.steps+1):
        model.train()
        batch=[encoded[rng.randrange(len(encoded))] for _ in range(16)]
        ids,attention,labels=collate(tok,batch)
        tick=time.perf_counter()
        loss=model(input_ids=ids,attention_mask=attention,labels=labels).loss
        loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.0)
        optimizer.step();optimizer.zero_grad()
        train_seconds+=time.perf_counter()-tick
        if step%32==0:print("TRAIN",step,"loss",round(loss.item(),4),"seconds",round(train_seconds,1),flush=True)
        if step in {64,128,256,args.steps}:
            score=validate(model,tok,dev,dev_encoded)
            history.append(dict(step=step,training_seconds=train_seconds,**score))
            print("DEV",step,json.dumps({k:v for k,v in score.items() if k!="predictions"}),flush=True)
            key=(score["accuracy"],-score["loss"])
            if key>best:
                best=key;best_step=step
                model.save_pretrained(output/"best_model");tok.save_pretrained(output/"best_model")
            (output/"learning_curve.json").write_text(json.dumps(dict(best_step=best_step,history=history),indent=2)+"\n",encoding="utf-8")
    manifest.update(best_step=best_step,training_seconds=train_seconds,total_seconds=time.perf_counter()-start)
    (output/"protocol.json").write_text(json.dumps(manifest,indent=2)+"\n",encoding="utf-8")
    print("TRAINING_COMPLETE",json.dumps(manifest),flush=True)


if __name__=="__main__":main()
