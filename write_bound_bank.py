"""Write a resumable v2 bank bound to the exact backbone and cell dataset."""
import argparse
import hashlib
import json
import os
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE","1")
import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from evaluate import LM
from lora_memory import LoRABank
from write_bank import locality_probes

ROOT=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model",required=True)
    parser.add_argument("--data",required=True)
    parser.add_argument("--out",required=True)
    parser.add_argument("--start-index",type=int,default=0)
    parser.add_argument("--end-index",type=int,default=None)
    parser.add_argument("--merge-from",nargs="+",help="Merge compatible disjoint/identical shards without training")
    args=parser.parse_args()
    model_path=ROOT/args.model;data=ROOT/args.data;target=ROOT/args.out
    target.parent.mkdir(parents=True,exist_ok=True)
    manifest_path=target.with_suffix(".manifest.json")
    identity=dict(model_sha256=sha(model_path/"model.safetensors"),cells_sha256=sha(data/"cells.jsonl"),
                  mode="v2",rank=4,max_steps=80,lr=0.005,stop_loss=0.03,locality_probes=30,seed_policy="cell_index")
    if target.exists():
        if not manifest_path.exists():raise SystemExit("Refusing an existing bank without binding metadata")
        old=json.loads(manifest_path.read_text())
        if any(old.get(k)!=v for k,v in identity.items()):raise SystemExit("Existing bank belongs to another configuration")
    cells=[json.loads(line) for line in (data/"cells.jsonl").read_text(encoding="utf-8").splitlines()]
    if args.merge_from:
        merged=dict(rank=4,cells={},write_log={},write_mode="v2")
        sources=[]
        for source in args.merge_from:
            path=ROOT/source
            manifest=json.loads(path.with_suffix(".manifest.json").read_text())
            if any(manifest.get(k)!=v for k,v in identity.items()):raise SystemExit("Incompatible shard")
            shard=torch.load(path)
            for cid,weights in shard["cells"].items():
                if cid in merged["cells"]:
                    if any(not torch.equal(left,right) for name,ab in weights.items() for left,right in zip(ab,merged["cells"][cid][name])):
                        raise SystemExit("Overlapping shards contain different tensors")
                    continue
                merged["cells"][cid]=weights
                merged["write_log"][cid]=shard["write_log"][cid]
            sources.append(dict(path=source,sha256=sha(path)))
        if set(merged["cells"])!={c["id"] for c in cells}:raise SystemExit("Merged bank is incomplete or contains foreign cells")
        torch.save(merged,target)
        manifest_path.write_text(json.dumps(dict(**identity,cells=len(cells),written=len(cells),complete=True,
              write_seconds=sum(log["seconds"] for log in merged["write_log"].values()),shards=sources),indent=2)+"\n",encoding="utf-8")
        print("BANK_MERGED",str(target),len(cells),flush=True)
        return
    torch.manual_seed(0);torch.set_num_threads(2)
    start=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True).eval()
    lm=LM(model,tok)
    probes=locality_probes(lambda p:lm.generate(p)[0])
    bank=LoRABank(model,tok,rank=4,write_mode="v2",locality_probes=probes)
    if target.exists():bank.load(str(target))
    def save():
        bank.save(str(target))
        metadata=dict(**identity,cells=len(cells),written=len(bank.cells),complete=len(bank.cells)==len(cells),
                      write_seconds=sum(log["seconds"] for log in bank.write_log.values()),
                      wall_seconds=time.perf_counter()-start)
        manifest_path.write_text(json.dumps(metadata,indent=2)+"\n",encoding="utf-8")
    for index,c in enumerate(cells):
        if index<args.start_index or (args.end_index is not None and index>=args.end_index):continue
        if c["id"] in bank.cells:continue
        bank.write_cell(c,seed=index,max_steps=80)
        if (index+1)%25==0:
            save()
            print("BANK_WRITE",index+1,"/",len(cells),"seconds",round(time.perf_counter()-start,1),flush=True)
    save()
    print("BANK_COMPLETE" if len(bank.cells)==len(cells) else "BANK_SHARD_COMPLETE",
          str(target),len(bank.cells),"/",len(cells),round(time.perf_counter()-start,1),flush=True)


if __name__=="__main__":main()
