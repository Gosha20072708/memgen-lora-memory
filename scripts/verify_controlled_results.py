"""Verify archived predictions against questions; no model weights required."""
import gzip
import json
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from lm_format import is_correct

ARCHIVE=ROOT/"experiments/controlled_memory/results"


def rows(path):
    data=gzip.decompress(path.read_bytes()) if path.suffix==".gz" else path.read_bytes()
    return [json.loads(line) for line in data.decode("utf-8").splitlines()]


def main():
    checked=[];compared=0
    datasets={7:ROOT/"data/queries.jsonl",17:ARCHIVE/"datasets/seed17/queries.jsonl.gz",
              31:ARCHIVE/"datasets/seed31/queries.jsonl.gz"}
    folders=[("controlled_memory",7),("planned_seed7",7),("structured_seed7",7),
             ("trained_paired_seed17",17),("planned_seed17",17)]+[(f"transfer_seed{seed}",seed) for seed in [7,17,31]]
    counts=dict(controlled_memory=12,planned_seed7=3,structured_seed7=1,trained_paired_seed17=8,planned_seed17=4)
    for name,seed in folders:
        questions=rows(datasets[seed]);by_id={q["id"]:q for q in questions}
        paths=list((ARCHIVE/name).glob("raw_*.jsonl.gz"))
        assert len(paths)==counts.get(name,3),f"Missing or extra conditions: {name}"
        for path in paths:
            data=rows(path)
            expected=[q for q in questions if q["gold"]] if path.name.endswith("_oracle.jsonl.gz") else questions
            assert [r["id"] for r in data]==[q["id"] for q in expected],str(path)
            for r in data:
                q=by_id[r["id"]]
                assert r["gold"]==q["gold"] and r["answer"]==q["answer"],(name,r["id"])
                assert r["ok"]==is_correct(r["pred"],q["aliases"]),(name,r["id"])
            raw=ROOT/"runs"/name/path.name[:-3]
            if raw.exists():
                assert gzip.decompress(path.read_bytes())==raw.read_bytes(),str(path)
                compared+=1
            checked.append(dict(folder=name,condition=path.name[4:-9],n=len(data),correct=sum(r["ok"] for r in data)))
    identical={}
    for seed in [7,17]:
        left=rows(ARCHIVE/f"planned_seed{seed}/raw_lora_planned.jsonl.gz")
        right=rows(ARCHIVE/("structured_seed7" if seed==7 else "planned_seed17")/"raw_kv_planned.jsonl.gz")
        assert all(a["id"]==b["id"] and a["pred"]==b["pred"] for a,b in zip(left,right))
        identical[str(seed)]=len(left)
    output=ROOT/"experiments/controlled_memory/AUDIT.json"
    output.write_text(json.dumps(dict(conditions=len(checked),rows=sum(r["n"] for r in checked),
          label_and_correctness_checks="passed",gzip_decoding="passed",local_raw_files_matched=compared,
          planned_lora_kv_identical=identical,checked=checked),indent=2)+"\n",encoding="utf-8")
    print(len(checked),"conditions;",sum(r["n"] for r in checked),"rows verified")


if __name__=="__main__":main()
