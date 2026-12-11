#!/bin/bash
cd ~/Desktop/gradelens
export PYTHONPATH=src
PY=./.venv/bin/python

echo "[$(date +%H:%M)] reading benchmark on the clean scans"
$PY -c "
import sys, json, time; sys.path.insert(0,'src')
from pathlib import Path
from gradelens.evaluate import ocr_benchmark
t=time.time(); out=ocr_benchmark(Path('data/raw')); out['seconds']=round(time.time()-t)
Path('reports').mkdir(exist_ok=True)
Path('reports/ocr_benchmark.json').write_text(json.dumps(out, indent=2))
print(out, flush=True)
" || exit 1

echo "[$(date +%H:%M)] scoring the test split"
$PY -m gradelens.cli evaluate --split test || exit 1

echo "[$(date +%H:%M)] writing the README"
$PY scripts/make_readme.py || exit 1
echo "[$(date +%H:%M)] ALL DONE"
