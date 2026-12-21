"""Evaluate the dev-selected reader on the existing world and two fresh worlds."""
import json
import shutil
import subprocess
import sys
from pathlib import Path

import generator

ROOT=Path(__file__).resolve().parent


def main():
    protocol=json.loads((ROOT/"runs/reading_probe/protocol.json").read_text())
    assert protocol["best_step"] in {0,64,128,256,512}
    for seed in [7,17,31]:
        output=ROOT/f"runs/transfer_seed{seed}"
        output.mkdir(parents=True,exist_ok=True)
        if seed==7:
            data=ROOT/"data"
            source=ROOT/"runs/controlled_memory/classifier.joblib"
            if source.exists() and not (output/"classifier.joblib").exists():
                shutil.copy2(source,output/"classifier.joblib")
        elif seed==17:
            data=ROOT/"runs/controlled_seed17/data"
            if not (data/"queries.jsonl").exists():generator.generate(seed=seed,out=str(data))
        else:
            data=output/"data"
            if not (data/"queries.jsonl").exists():generator.generate(seed=seed,out=str(data))
        command=[sys.executable,"-X","utf8",str(ROOT/"run_controlled.py"),
                 "--model","runs/reading_probe/best_model","--data",str(data),"--bank","none",
                 "--out",str(output),"--methods","text_single,text_multi,text_oracle","--resume"]
        print("TRANSFER_WORLD",seed,flush=True)
        subprocess.run(command,cwd=ROOT,check=True)


if __name__=="__main__":main()
