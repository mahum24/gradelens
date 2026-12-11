#!/bin/bash
# Wait for the downloads and the index, then score everything and write the README.
cd ~/Desktop/gradelens
export PYTHONPATH=src
PY=./.venv/bin/python

echo "[$(date +%H:%M)] waiting for the catalogue index"
until [ -f data/raw/tcgdex_vectors.npz ]; do sleep 20; done

echo "[$(date +%H:%M)] waiting for the photographs"
until [ "$(find data/raw/photos/data/slabs -name '*.jpg' 2>/dev/null | wc -l)" -gt 740 ] \
   && [ "$(find data/raw/photos/data/eval-ebay -name '*.jpg' 2>/dev/null | wc -l)" -gt 690 ]; do
  if ! pgrep -f fetch_photos.py > /dev/null; then
    echo "[$(date +%H:%M)] fetch stopped early; restarting it"
    HF_HUB_DISABLE_PROGRESS_BARS=1 nohup $PY scripts/fetch_photos.py >> photos2.log 2>&1 &
  fi
  sleep 30
done
echo "[$(date +%H:%M)] photographs ready"

echo "[$(date +%H:%M)] waiting for the clean-scan reading benchmark"
until [ -f reports/ocr_benchmark.json ]; do sleep 20; done

echo "[$(date +%H:%M)] scoring the test split"
$PY -m gradelens.cli evaluate --split test || exit 1

echo "[$(date +%H:%M)] writing the README"
$PY scripts/make_readme.py || exit 1
echo "[$(date +%H:%M)] ALL DONE"
