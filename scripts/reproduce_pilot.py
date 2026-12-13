"""Run the unchanged evaluator with the supplied, verified CPU pilot bank."""
import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from verify_artifacts import ROOT, sha256, verify


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="runs/reproduced")
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    if args.limit < 0:
        parser.error("--limit must be zero or positive")
    verify()
    output = Path(args.out)
    if not output.is_absolute():
        output = ROOT / output
    output.mkdir(parents=True, exist_ok=True)
    source = ROOT / "results_v2/lora_bank.pt"
    target = output / "lora_bank.pt"
    if target.exists():
        if sha256(target) != sha256(source):
            raise SystemExit("The output folder contains a different LoRA bank. Choose a new --out folder.")
    else:
        shutil.copy2(source, target)
    command = [sys.executable, str(ROOT / "evaluate.py"), "--model", str(ROOT / "ckpt_final"),
               "--data", str(ROOT / "data"), "--out", str(output), "--calib", str(ROOT / "calib.json"),
               "--methods", "mrh_final,kvh_final"]
    if args.limit:
        command.extend(["--limit", str(args.limit)])
    raise SystemExit(subprocess.run(command, cwd=ROOT).returncode)


if __name__ == "__main__":
    main()
