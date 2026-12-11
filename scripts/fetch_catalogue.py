"""Build the reference catalogue from every set the photographs reference."""
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from gradelens import tcgdex
from gradelens.data import photos

root = Path("data/raw")
wanted = Counter()
for subset in ("eval-ebay", "classifieds"):
    for photo in photos(root, subset):
        if photo.card_id and not photo.lot:
            wanted[tcgdex.set_of(photo.card_id.split(":")[-1])] += 1

print(f"{len(wanted)} sets referenced by the photographs", flush=True)
cards = tcgdex.fetch([code for code, _ in wanted.most_common()], root)
print(f"catalogue holds {len(cards)} cards", flush=True)
print("CATALOGUE DONE", flush=True)
