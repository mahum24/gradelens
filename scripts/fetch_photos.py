"""Download the photograph set, patiently: Hugging Face rate-limits anonymous IPs."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gradelens.data import fetch_photos

wait = 30
for attempt in range(60):
    try:
        print("photos ->", fetch_photos(Path("data/raw")), flush=True)
        break
    except Exception as error:
        print(f"attempt {attempt + 1}: {type(error).__name__}; waiting {wait}s", flush=True)
        time.sleep(wait)
        wait = min(int(wait * 1.6), 600)
else:
    print("GAVE UP", flush=True)
print("PHOTOS DONE", flush=True)
