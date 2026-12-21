"""Isolated five-cell write timing, not an extrapolated full-bank measurement."""
import json
import os
import random
import time
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM,AutoTokenizer

from evaluate import LM
from lora_memory import LoRABank
from run_controlled import digest,dump,load_lines
from write_bank import locality_probes

ROOT=Path(__file__).resolve().parent


def main():
    output=ROOT/"runs/write_benchmark";output.mkdir(parents=True,exist_ok=True)
    model_path=ROOT/"runs/reading_probe/best_model"
    cells_path=ROOT/"runs/controlled_seed17/data/cells.jsonl"
    cells=load_lines(cells_path)
    selected=random.Random(9217).sample(range(len(cells)),5)
    torch.manual_seed(0);torch.set_num_threads(2)
    setup=time.perf_counter()
    tok=AutoTokenizer.from_pretrained(str(model_path),local_files_only=True)
    model=AutoModelForCausalLM.from_pretrained(str(model_path),local_files_only=True).eval()
    lm=LM(model,tok)
    probes=locality_probes(lambda p:lm.generate(p)[0])
    bank=LoRABank(model,tok,rank=4,write_mode="v2",locality_probes=probes)
    setup=time.perf_counter()-setup
    rows=[]
    for index in selected:
        start=time.perf_counter();cpu=time.process_time()
        log=bank.write_cell(cells[index],seed=index,max_steps=80)
        rows.append(dict(index=index,id=cells[index]["id"],seconds=time.perf_counter()-start,
                         cpu_seconds=time.process_time()-cpu,steps=log["steps"],loss=log["loss"]))
        print("WRITE_TIMING",json.dumps(rows[-1]),flush=True)
    start=time.perf_counter()
    bank_path=output/"sample_bank.pt";bank.save(str(bank_path))
    with bank_path.open("rb+") as stream:os.fsync(stream.fileno())
    serialization=time.perf_counter()-start
    # Address-index construction is shared. These are stored fact values only.
    records=[{key:cells[index][key] for key in ["id","s","rel","o","answer","text"]} for index in selected]
    payload="".join(json.dumps(record,ensure_ascii=False)+"\n" for record in records).encode("utf-8")
    start=time.perf_counter()
    with (output/"sample_records.jsonl").open("wb") as stream:
        stream.write(payload);stream.flush();os.fsync(stream.fileno())
    text_seconds=time.perf_counter()-start
    dump(output/"summary.json",dict(model_sha256=digest(model_path/"model.safetensors"),cells_sha256=digest(cells_path),
         n=5,seed=9217,threads=2,setup_seconds=setup,records=rows,
         lora_seconds=sum(r["seconds"] for r in rows),lora_cpu_seconds=sum(r["cpu_seconds"] for r in rows),
         lora_serialization_seconds=serialization,lora_bytes=bank_path.stat().st_size,
         structured_write_seconds=text_seconds,structured_bytes=len(payload),
         caveat="Five sampled cells only; classifier/index construction is shared and excluded; no full-bank extrapolation."))
    print("WRITE_TIMING_COMPLETE",flush=True)


if __name__=="__main__":main()
