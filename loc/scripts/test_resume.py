"""Check that a run killed inside an epoch and resumed from its mid-epoch checkpoint ends where an uninterrupted run ends.
Smoke data (400 train proteins), ESM-2 35M, 2 epochs, checkpoint every ~3 s. Needs the GPU for about 2 minutes. No test-set scoring (--no_test).
Usage: venv/Scripts/python.exe loc/scripts/test_resume.py"""
import json, shutil, subprocess, sys
from pathlib import Path
root = Path(__file__).resolve().parents[2]; tmp = root / "loc" / "models" / "_resume_test"
shutil.rmtree(tmp, ignore_errors=True)
args = lambda out: [sys.executable, str(root / "loc/scripts/train_loc.py"), "--base", "facebook/esm2_t12_35M_UR50D", "--out", str(out), "--smoke", "--no_test",
                    "--epochs", "2", "--bs", "4", "--accum", "2", "--seed", "7", "--ckpt_minutes", "0.05", "--resume"]
def run(out, kill_on=None):
    p = subprocess.Popen(args(out), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, cwd=root)
    for line in p.stdout:
        if line.startswith(("CHECKPOINT", "RESUMED", "{")): print(f"  [{out.name}] {line.rstrip()}")
        if kill_on and line.startswith(kill_on): p.kill(); p.wait(); print(f"  [{out.name}] KILLED"); return False
    return p.wait() == 0
print("A: uninterrupted"); assert run(tmp / "A")
print("B: killed at the first mid-epoch checkpoint of epoch 2, then resumed")
assert not run(tmp / "B", kill_on="CHECKPOINT epoch 2 batch"); assert run(tmp / "B")
ha, hb = (json.loads((tmp / x / "dev_results.json").read_text())["val_history"] for x in "AB")
keys = ["train_loss", "dev_macro_auroc_loc", "dev_sp_auroc", "dev_macro_ap_loc"]
worst = max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-9) for a, b in zip(ha, hb) for k in keys)
for a, b in zip(ha, hb): print("  epoch", a["epoch"], {k: (round(a[k], 4), round(b[k], 4)) for k in keys})
print(f"max relative difference A vs B: {worst:.2e}", "PASS" if worst < 1e-2 else "FAIL (bf16/cuDNN nondeterminism is ~1e-3; much larger means the resume is wrong)")
shutil.rmtree(tmp, ignore_errors=True)
