"""Package src/*.py into a self-contained Kaggle script kernel and push it.

usage: python src/kaggle_job.py <slug> "<cmd1>" "<cmd2>" ... [--acc NvidiaTeslaT4]
Each cmd is a python command line relative to src, e.g. "train_te.py --model xgb --name x".
"""
import sys, json, base64, subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
args = sys.argv[1:]
acc = "NvidiaTeslaT4"
if "--acc" in args:
    i = args.index("--acc"); acc = args[i + 1]; del args[i:i + 2]
slug, cmds = args[0], args[1:]
files = {f.name: base64.b64encode(f.read_bytes()).decode() for f in (ROOT / "src").glob("*.py")}
runner = f'''import base64, os, subprocess, sys, glob
os.makedirs("/kaggle/working/src", exist_ok=True)
FILES = {json.dumps(files)}
for n, b in FILES.items():
    open(f"/kaggle/working/src/{{n}}", "wb").write(base64.b64decode(b))
cands = glob.glob("/kaggle/input/**/train.csv", recursive=True)
os.environ["DATA_DIR"] = os.path.dirname([c for c in cands if "playground" in c][0])
os.environ["OUT_DIR"] = "/kaggle/working"
subprocess.run("nvidia-smi; pip list 2>/dev/null | grep -iE 'xgboost|lightgbm|catboost|torch '", shell=True)
for cmd in {json.dumps(cmds)}:
    print("#### RUN", cmd, flush=True)
    r = subprocess.run(f"cd /kaggle/working/src && python -u {{cmd}}", shell=True)
    print("#### EXIT", r.returncode, flush=True)
'''
d = ROOT / "kaggle_jobs" / slug
d.mkdir(parents=True, exist_ok=True)
(d / "run.py").write_text(runner)
meta = {"id": f"oppenheimer6th/{slug}", "title": slug, "code_file": "run.py", "language": "python",
        "kernel_type": "script", "is_private": "true", "enable_gpu": "true" if "Tesla" in acc or "Gpu" in acc else "false",
        "enable_tpu": "true" if "Tpu" in acc else "false", "enable_internet": "true", "machine_shape": "",
        "dataset_sources": [], "competition_sources": ["playground-series-s6e11"], "kernel_sources": [], "model_sources": []}
(d / "kernel-metadata.json").write_text(json.dumps(meta, indent=1))
cmd = ["kaggle", "kernels", "push", "-p", str(d)] + ([] if acc == "cpu" else ["--accelerator", acc])
subprocess.run(cmd, check=True)
