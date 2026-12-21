"""Controlled LoRA/text study on the frozen CPU pilot; no retraining by default."""
import argparse
import hashlib
import json
import os
import platform
import random
import statistics
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")

import joblib
import numpy as np
import torch
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer

from address import EntityLinker, HybridAddresser
from calibrate import train_classifier
from controlled_memory import ControlledReader, OracleAddresser, RankedAddresser, TextOnlyBank
from evaluate import LM, Retriever, group_key
from lm_format import format_prompt, gold_steps, is_correct, normalize, parse_answer
from lora_memory import LoRABank

ROOT = Path(__file__).resolve().parent


def load_lines(path):
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines()]


def dump(path, value):
    Path(path).write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False)+"\n",encoding="utf-8")


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def validate_resume(previous,current,raw_paths):
    """Never reuse labels/predictions from another dataset or backbone."""
    for key in ["model_sha256","data_sha256","n_queries"]:
        if previous.get(key)!=current.get(key):
            raise ValueError(f"Resume metadata differs: {key}")
    if previous.get("bank_sha256")!=current.get("bank_sha256"):
        if any(not path.stem.startswith("raw_text_") for path in raw_paths):
            raise ValueError("Cannot reuse LoRA/both predictions from another bank")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups["ALL"].append(row)
        groups["POSITIVE" if row["gold"] else "NEGATIVE"].append(row)
        groups[row["group"]].append(row)
        groups[row["type"]+"@"+row.get("tpl_split","unknown")].append(row)
    output = {}
    for name, items in groups.items():
        positive = [row for row in items if row["gold"]]
        result = dict(n=len(items),correct=sum(row["ok"] for row in items),
                      acc=statistics.mean(row["ok"] for row in items))
        for field in ["seconds","cpu_seconds","address_seconds","forward_calls","input_positions",
                      "generated_tokens_all_attempts","cell_activations","segment_input_positions"]:
            result[field] = (None if field=="cpu_seconds" and not all(field in row for row in items)
                             else statistics.mean(row.get(field,0) for row in items))
        if all("seconds" in row for row in items):
            result["latency_p50"] = float(np.quantile([r["seconds"] for r in items],0.5))
            result["latency_p95"] = float(np.quantile([r["seconds"] for r in items],0.95))
        if positive:
            result["abstain_positive"] = statistics.mean(normalize(r["pred"])=="unknown" for r in positive)
            result["accepted_all_gold"] = statistics.mean(set(r["gold"]).issubset(r["retrieved"]) for r in positive)
            result["attempted_all_gold"] = statistics.mean(set(r["gold"]).issubset({a["cell"] for a in r["attempts"]}) for r in positive)
        output[name] = result
    return output


def run_condition(name, rows, reader, path, diagnostic=False):
    results = []
    with path.open("w",encoding="utf-8") as stream:
        for index,q in enumerate(rows):
            if diagnostic:
                reader.ad.gold_path = list(q["gold"])
            result = reader.answer({"question":q["question"]})
            row = dict(id=q["id"],type=q["type"],subtype=q["subtype"],group=group_key(q),
                       tpl_split=q.get("tpl_split"),gold=q["gold"],answer=q["answer"],
                       ok=is_correct(result["pred"],q["aliases"]),**result)
            results.append(row)
            stream.write(json.dumps(row,ensure_ascii=False)+"\n")
            if (index+1)%100==0:
                print(name,index+1,"correct",sum(r["ok"] for r in results),flush=True)
    return summarize(results)


def diagnostic_generation(lm,bank,cells,queries,output):
    cell={c["id"]:c for c in cells}
    rows=[]
    for c in cells:
        question=c["write_qa"][0][0]
        for mode in ["lora","text","both"]:
            bank.activate([c["id"]]) if mode!="text" else bank.deactivate()
            context=[c["text"]] if mode!="lora" else None
            raw,pt,gt=lm.generate(format_prompt(question,context))
            rows.append(dict(kind="canonical",mode=mode,id=c["id"],relation=c["rel"],
                             pred=parse_answer(raw),ok=is_correct(parse_answer(raw),c["aliases"]),raw=raw))
            bank.deactivate()
    print("CANONICAL_DIAGNOSTIC_DONE",flush=True)
    for q in queries:
        if q["type"] not in {"multihop","bridge_named","indirect_persona","multihop_bridge"}: continue
        steps=gold_steps(q,cell)
        prefix=f"Steps: {steps}\n"
        if q["type"]=="multihop":
            final=cell[q["gold"][-1]]
            for mode in ["lora","text","both"]:
                bank.activate([final["id"]]) if mode!="text" else bank.deactivate()
                prompt=format_prompt(q["question"],[final["text"]] if mode!="lora" else None)+prefix
                raw,pt,gt=lm.generate(prompt)
                rows.append(dict(kind="gold_previous_steps",mode=mode,id=q["id"],type=q["type"],
                                 group=group_key(q),pred=parse_answer(raw),ok=is_correct(parse_answer(raw),q["aliases"]),raw=raw))
                bank.deactivate()
        else:
            bank.deactivate()
            raw,pt,gt=lm.generate(format_prompt(q["question"])+prefix)
            rows.append(dict(kind="gold_fact_then_bridge",mode="base",id=q["id"],type=q["type"],
                             subtype=q["subtype"],group=group_key(q),pred=parse_answer(raw),
                             ok=is_correct(parse_answer(raw),q["aliases"]),raw=raw))
    with (output/"diagnostic.jsonl").open("w",encoding="utf-8") as stream:
        for row in rows:stream.write(json.dumps(row,ensure_ascii=False)+"\n")
    grouped=defaultdict(list)
    for row in rows:
        grouped[row["kind"]+"/"+row["mode"]+"/"+row.get("group","ALL")].append(row)
        if row.get("subtype"):grouped[row["kind"]+"/"+row["type"]+"/"+row["subtype"]].append(row)
    summary={name:dict(n=len(items),correct=sum(r["ok"] for r in items),acc=statistics.mean(r["ok"] for r in items)) for name,items in grouped.items()}
    dump(output/"diagnostic_summary.json",summary)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data",default="data")
    parser.add_argument("--model",default="ckpt_final")
    parser.add_argument("--bank",default="results_v2/lora_bank.pt",help="Path to a compatible bank; 'none' for text-only conditions")
    parser.add_argument("--out",default="runs/controlled_memory")
    parser.add_argument("--limit",type=int,default=0)
    parser.add_argument("--methods",default="lora_multi,text_multi,both_multi,lora_single,text_single,both_single,lora_bm25,text_bm25,both_bm25,lora_oracle,text_oracle,both_oracle")
    parser.add_argument("--diagnostics",action="store_true")
    parser.add_argument("--resume",action="store_true")
    args=parser.parse_args()
    output=ROOT/args.out;output.mkdir(parents=True,exist_ok=True)
    data=ROOT/args.data; model_path=ROOT/args.model; bank_path=ROOT/args.bank
    torch.set_num_threads(2);torch.manual_seed(0);random.seed(0);np.random.seed(0)
    world=json.loads((data/"world.json").read_text(encoding="utf-8"))
    cells=load_lines(data/"cells.jsonl");queries=load_lines(data/"queries.jsonl")
    calib=json.loads((ROOT/"calib.json").read_text())
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True).eval()
    lm=LM(model,tok)
    if args.bank=="none":
        if any(not name.startswith("text_") for name in args.methods.split(",")) or args.diagnostics:
            raise SystemExit("--bank none permits only text_* methods and no LoRA diagnostics")
        bank=TextOnlyBank()
    else:
        supplied=json.loads((ROOT/"artifacts-manifest.json").read_text())
        supplied_hash={item["path"]:item["sha256"] for item in supplied["files"]}
        current_bank=digest(bank_path)
        if current_bank==supplied_hash["results_v2/lora_bank.pt"]:
            if digest(model_path/"model.safetensors")!=supplied_hash["ckpt_final/model.safetensors"] or digest(data/"cells.jsonl")!=digest(ROOT/"data/cells.jsonl"):
                raise SystemExit("The original bank is incompatible with this backbone or world")
        else:
            binding=bank_path.with_suffix(".manifest.json")
            if not binding.exists():raise SystemExit("New banks require a .manifest.json binding; use write_bound_bank.py")
            identity=json.loads(binding.read_text())
            if not identity.get("complete") or identity["model_sha256"]!=digest(model_path/"model.safetensors") or identity["cells_sha256"]!=digest(data/"cells.jsonl"):
                raise SystemExit("Bank binding does not match the model and dataset")
        bank=LoRABank(model,tok,rank=4);bank.load(str(bank_path))
    load_seconds=time.perf_counter()-start
    bm=Retriever(cells,"bm25multi");lk=EntityLinker(world)
    cache=output/"classifier.joblib"
    classifier_key=digest(data/"cells.jsonl")
    start=time.perf_counter()
    if args.resume and cache.exists():
        saved=joblib.load(cache)
        if saved["key"]!=classifier_key:raise SystemExit("Classifier cache belongs to another dataset")
        classifier=saved["classifier"];fit_seconds=None
    else:
        classifier=train_classifier(test_seed=world["seed"],test_cells=cells,test_linker=lk)
        fit_seconds=time.perf_counter()-start
        joblib.dump(dict(key=classifier_key,classifier=classifier),cache)
    addresser=HybridAddresser(world,cells,classifier,bm,gate=calib["gate"])
    if args.limit:
        queries=random.Random(137).sample(queries,min(args.limit,len(queries)))
    methods=args.methods.split(",")
    metadata=dict(model_sha256=digest(model_path/"model.safetensors"),bank_sha256=digest(bank_path) if args.bank!="none" else None,
                  data_sha256=digest(data/"queries.jsonl"),world_seed=world["seed"],n_queries=len(queries),
                  model_load_seconds=load_seconds,classifier_fit_seconds=fit_seconds,
                  cpu=platform.processor(),threads=torch.get_num_threads(),torch=torch.__version__,
                  transformers=transformers.__version__,methods=methods,
                  content_bytes=sum(len(c["text"].encode("utf-8")) for c in cells),
                  bank_bytes=bank_path.stat().st_size if args.bank!="none" else 0,parameters_per_cell=bank.n_params_per_cell(),
                  historical_bank_write_seconds=sum(row["seconds"] for row in bank.write_log.values()))
    if args.resume and (output/"metadata.json").exists():
        old=json.loads((output/"metadata.json").read_text())
        validate_resume(old,metadata,list(output.glob("raw_*.jsonl")))
        if old.get("classifier_fit_seconds") is not None:metadata["classifier_fit_seconds"]=old["classifier_fit_seconds"]
    dump(output/"metadata.json",metadata)
    summaries={}
    for name in methods:
        destination=output/f"raw_{name}.jsonl"
        if args.resume and destination.exists():
            saved=load_lines(destination)
            expected=len([q for q in queries if q["gold"]]) if name.endswith("_oracle") else len(queries)
            if len(saved)==expected:
                summaries[name]=summarize(saved);continue
        content,condition=name.split("_",1)
        diagnostic=condition=="oracle"
        address=OracleAddresser(addresser) if diagnostic else RankedAddresser(addresser,"bm25" if condition=="bm25" else "hybrid")
        reader=ControlledReader(lm,bank,address,world,content=content,tau_unlinked=calib["tau_unlinked_used"],
                                K=3,verify=True,rescue=False,switch=condition!="single",
                                max_rounds=1 if condition=="single" else 4,p_floor=calib["p_floor"])
        selected=[q for q in queries if q["gold"]] if diagnostic else queries
        summaries[name]=run_condition(name,selected,reader,destination,diagnostic)
        print("RESULT",name,json.dumps(summaries[name]["ALL"]),flush=True)
        dump(output/"summary.json",summaries)
        if name=="lora_multi" and args.data=="data" and args.model=="ckpt_final" and not args.limit:
            reference={r["id"]:r for r in load_lines(ROOT/"results_v2b/raw_mrh_final.jsonl")}
            differences=[r["id"] for r in load_lines(destination) if r["raw"]!=reference[r["id"]]["raw"] or r["pred"]!=reference[r["id"]]["pred"]]
            dump(output/"regression.json",dict(n=len(selected),differences=differences))
            if differences:raise SystemExit("Frozen LoRA baseline differs from the original pilot")
    dump(output/"summary.json",summaries)
    # Addressing alone: previous facts are correct; no content channel involved.
    offline=defaultdict(list)
    cell={c["id"]:c for c in cells}
    for q in queries:
        for index,gold in enumerate(q["gold"]):
            step=None if index==0 else cell[q["gold"][index-1]]["answer"]
            if index>0 and lk.link_step(step) is None:break
            rank,_=addresser.candidates(q["question"],index+1,step,q["gold"][:index])
            bm_rank=[cid for cid in bm.rank(q["question"]+(" "+step if step else "")) if cid not in q["gold"][:index]]
            key=group_key(q)+f"/hop{index+1}"
            offline[key].append(dict(hybrid=rank[0]==gold,bm25=bm_rank[0]==gold))
    dump(output/"addressing.json",{key:dict(n=len(values),hybrid=sum(v["hybrid"] for v in values),bm25=sum(v["bm25"] for v in values)) for key,values in offline.items()})
    if args.diagnostics:diagnostic_generation(lm,bank,cells,queries,output)


if __name__=="__main__":main()
