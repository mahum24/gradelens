"""Download both datasets, patiently: Hugging Face rate-limits anonymous IPs."""
import sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gradelens.data import fetch_catalogue, fetch_photos

root = Path("data/raw")
for name, fetch in (("catalogue", fetch_catalogue), ("photos", fetch_photos)):
    wait = 60
    for attempt in range(40):
        try:
            print(name, "->", fetch(root), flush=True)
            break
        except Exception as error:
            print(f"{name}: attempt {attempt + 1} failed ({type(error).__name__}); "
                  f"waiting {wait}s", flush=True)
            time.sleep(wait)
            wait = min(wait * 2, 900)
    else:
        print(name, "GAVE UP", flush=True)
print("DONE", flush=True)
