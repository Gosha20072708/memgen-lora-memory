"""Evaluate the exploratory canonical-access controller without test labels."""
import argparse
import json
import time
from pathlib import Path

import generator
import joblib
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from address import HybridAddresser
from controlled_memory import RankedAddresser,TextOnlyBank
from evaluate import LM,Retriever,group_key
from lm_format import is_correct
from lora_memory import LoRABank
from planned_memory import PlannedReader,train_planner
from run_controlled import dump,load_lines,summarize,digest

ROOT=Path(__file__).resolve().parent


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="data")
    parser.add_argument("--model",default="ckpt_final")
    parser.add_argument("--bank",default="results_v2/lora_bank.pt")
    parser.add_argument("--address-cache",default="runs/controlled_memory/classifier.joblib")
    parser.add_argument("--out",default="runs/planned_seed7")
    parser.add_argument("--content",default="lora,text,both,kv")
    args=parser.parse_args()
    output=ROOT/args.out;output.mkdir(parents=True,exist_ok=True)
    data=ROOT/args.data;world=json.loads((data/"world.json").read_text())
    cells=load_lines(data/"cells.jsonl");questions=load_lines(data/"queries.jsonl")
    # Planner hyperparameters are fixed. World 8 is diagnostic only; not used in fit.
    start=time.perf_counter()
    planner=train_planner()
    fit_seconds=time.perf_counter()-start
    cache=joblib.load(ROOT/args.address_cache)
    if cache["key"]!=digest(data/"cells.jsonl"):raise SystemExit("Address cache belongs to another world")
    classifier=cache["classifier"]
    tok=AutoTokenizer.from_pretrained(str(ROOT/args.model),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(ROOT/args.model),local_files_only=True).eval()
    torch.set_num_threads(2)
    lm=LM(model,tok)
    if args.bank=="none":
        if any(mode not in {"text","kv"} for mode in args.content.split(",")):raise SystemExit("No bank: text/kv content only")
        bank=TextOnlyBank()
    else:
        manifest_path=(ROOT/args.bank).with_suffix(".manifest.json")
        if manifest_path.exists():
            binding=json.loads(manifest_path.read_text())
            assert binding["complete"] and binding["model_sha256"]==digest(ROOT/args.model/"model.safetensors") and binding["cells_sha256"]==digest(data/"cells.jsonl")
        else:
            original=json.loads((ROOT/"artifacts-manifest.json").read_text())
            hashes={item["path"]:item["sha256"] for item in original["files"]}
            assert digest(ROOT/args.bank)==hashes["results_v2/lora_bank.pt"] and digest(ROOT/args.model/"model.safetensors")==hashes["ckpt_final/model.safetensors"] and digest(data/"cells.jsonl")==digest(ROOT/"data/cells.jsonl")
        bank=LoRABank(model,tok,rank=4);bank.load(str(ROOT/args.bank))
    calib=json.loads((ROOT/"calib.json").read_text())
    base=HybridAddresser(world,cells,classifier,Retriever(cells,"bm25multi"),gate=calib["gate"])
    summary={}
    for mode in args.content.split(","):
        reader=PlannedReader(lm,bank,RankedAddresser(base),world,planner,mode)
        rows=[]
        with (output/f"raw_{mode}_planned.jsonl").open("w",encoding="utf-8") as stream:
            for i,q in enumerate(questions):
                result=reader.answer({"question":q["question"]})
                row=dict(id=q["id"],type=q["type"],subtype=q["subtype"],group=group_key(q),
                         tpl_split=q.get("tpl_split"),gold=q["gold"],answer=q["answer"],ok=is_correct(result["pred"],q["aliases"]),**result)
                rows.append(row);stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                if (i+1)%100==0:print("PLANNED",mode,i+1,sum(r["ok"] for r in rows),flush=True)
        summary[mode+"_planned"]=summarize(rows)
        dump(output/"summary.json",summary)
    positive=[q for q in questions if q["gold"]]
    plan_accuracy=sum(planner.predict(base.lk.mask(q["question"]))[:2]==(len(q["gold"]),q["type"] in {"bridge_named","indirect_persona","multihop_bridge"}) for q in positive)/len(positive)
    dump(output/"metadata.json",dict(world_seed=world["seed"],model_sha256=digest(ROOT/args.model/"model.safetensors"),
         data_sha256=digest(data/"queries.jsonl"),bank_sha256=digest(ROOT/args.bank) if args.bank!="none" else None,
         plan_fit_seconds=fit_seconds,plan_positive_accuracy=plan_accuracy,planner_train_seeds=list(range(4001,4041)),
         assumptions="functional known schema; canonical questions; fuzzy-only identities deferred; not a frozen-controller comparison"))
    print("PLANNED_COMPLETE",json.dumps({k:v["ALL"] for k,v in summary.items()}),flush=True)


if __name__=="__main__":main()
