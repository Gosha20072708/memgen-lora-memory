"""Interleaved latency benchmark; run after training/writing processes stop."""
import argparse
import json
import random
from collections import defaultdict
from pathlib import Path

import joblib
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from address import HybridAddresser
from controlled_memory import ControlledReader,RankedAddresser
from evaluate import LM,Retriever,group_key
from lora_memory import LoRABank
from lm_format import is_correct
from planned_memory import PlannedReader,train_planner
from run_controlled import dump,load_lines,summarize

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--study",default="runs/controlled_memory")
    parser.add_argument("--per-group",type=int,default=4)
    parser.add_argument("--repeats",type=int,default=2)
    args=parser.parse_args()
    output=ROOT/args.study
    world=json.loads((ROOT/"data/world.json").read_text())
    cells=load_lines(ROOT/"data/cells.jsonl");questions=load_lines(ROOT/"data/queries.jsonl")
    calib=json.loads((ROOT/"calib.json").read_text())
    grouped=defaultdict(list)
    for q in questions:grouped[group_key(q)].append(q)
    rng=random.Random(9217)
    selected=[q for key in sorted(grouped) for q in rng.sample(grouped[key],min(args.per_group,len(grouped[key])))]
    tok=AutoTokenizer.from_pretrained(str(ROOT/"ckpt_final"),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/"ckpt_final"),local_files_only=True).eval()
    torch.set_num_threads(2)
    lm=LM(model,tok);bank=LoRABank(model,tok,rank=4);bank.load(str(ROOT/"results_v2/lora_bank.pt"))
    classifier=joblib.load(output/"classifier.joblib")["classifier"]
    base=HybridAddresser(world,cells,classifier,Retriever(cells,"bm25multi"),gate=calib["gate"])
    readers={}
    for content in ["lora","text","both"]:
        for rounds in [1,4]:
            name=content+("_single" if rounds==1 else "_multi")
            readers[name]=ControlledReader(lm,bank,RankedAddresser(base),world,content=content,
                tau_unlinked=calib["tau_unlinked_used"],K=3,verify=True,rescue=False,
                switch=rounds>1,max_rounds=rounds,p_floor=calib["p_floor"])
    planner=train_planner()
    for content in ["lora","kv"]:
        readers[content+"_planned"]=PlannedReader(lm,bank,RankedAddresser(base),world,planner,content)
    for reader in readers.values():reader.answer({"question":selected[0]["question"]})
    results=defaultdict(list)
    with (output/"timing.jsonl").open("w",encoding="utf-8") as stream:
        for repeat in range(args.repeats):
            order=list(selected);rng.shuffle(order)
            for index,q in enumerate(order):
                methods=list(readers);rng.shuffle(methods)
                for name in methods:
                    result=readers[name].answer({"question":q["question"]})
                    row=dict(method=name,repeat=repeat,id=q["id"],type=q["type"],group=group_key(q),
                             tpl_split=q.get("tpl_split"),gold=q["gold"],ok=is_correct(result["pred"],q["aliases"]),**result)
                    results[name].append(row)
                    stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                if (index+1)%12==0:print("TIMING",repeat+1,index+1,"/",len(order),flush=True)
    summary={name:summarize(rows)["ALL"] for name,rows in results.items()}
    # Equal task strata deliberately overrepresent some tasks. Also estimate
    # the full 600-question mix using the original group frequencies.
    weighted={}
    for name,rows in results.items():
        strata=summarize(rows)
        weighted[name]={field:sum(len(items)/len(questions)*strata[key][field] for key,items in grouped.items())
                        for field in ["seconds","cpu_seconds","forward_calls","input_positions","acc"]}
    dump(output/"timing_summary.json",dict(queries=len(selected),repeats=args.repeats,
         seed=9217,selection="four questions per task/subtype group; method order interleaved",
         training_running=False,methods=summary,weighted_full_mix=weighted))
    print("TIMING_COMPLETE",json.dumps(summary),flush=True)


if __name__=="__main__":main()
