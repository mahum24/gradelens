"""The two public datasets this project runs on. Both are real; neither is generated.

catalogue  netprtony/pokemon-cards-image-and-annotations
           4,033 official card scans over 282 sets, each with the two fields
           printed on the card that identify it: name and collector number.
           This is the reference every photograph is matched against.

photos     LeoTri/pokemon-card-photos (CC BY-NC 4.0, research use)
           2,462 real-world photographs: eBay listings, graded slabs, and the
           first picture of a classified ad. Each carries the four corners of
           the card in the frame, and, depending on the subset, the card's
           catalogue id, the grading company and the grade on the slab.
           Photographs, not scans: phone cameras, glare, sleeves, angles.
"""
from __future__ import annotations

import json
from ast import literal_eval
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import snapshot_download

CATALOGUE_REPO = "netprtony/pokemon-cards-image-and-annotations"
PHOTOS_REPO = "LeoTri/pokemon-card-photos"
SUBSETS = ("eval-ebay", "slabs", "classifieds")


# --------------------------------------------------------------------------- #
# catalogue
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CatalogueCard:
    card_id: str          # "base1-15": set code and collector number
    image_path: Path
    name: str             # printed name, "Venusaur"
    number: str           # printed collector number, "15/102"

    @property
    def set_code(self) -> str:
        return self.card_id.rsplit("-", 1)[0]


def fetch_catalogue(root: Path) -> Path:
    return Path(
        snapshot_download(
            CATALOGUE_REPO, repo_type="dataset", local_dir=root / "catalogue",
            max_workers=2,
        )
    )


def _identity(blob: dict) -> tuple[str, str]:
    """The ground truth is a list of single-key dicts; flatten it."""
    name, number = "", ""
    for item in blob.get("gt_parse", {}).get("card_details", []):
        name = item.get("name_en") or name
        number = item.get("card_number") or number
    return name, number


def catalogue(root: Path) -> list[CatalogueCard]:
    """Every catalogue card we hold, both of the dataset's splits, in id order."""
    base = root / "catalogue"
    cards: list[CatalogueCard] = []
    for split in ("train", "test"):
        for image in sorted((base / split / "images").glob("*.jpg")):
            truth = base / split / "ground_truth" / f"{image.stem}.json"
            if not truth.exists():
                continue
            name, number = _identity(json.loads(truth.read_text()))
            cards.append(CatalogueCard(image.stem, image, name, number))
    return cards


# --------------------------------------------------------------------------- #
# photographs
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Photo:
    """One real photograph and whatever the dataset knows about it."""

    file_name: str
    subset: str
    split: str
    image_path: Path
    quads: list[list[list[float]]] = field(default_factory=list)
    card_id: str | None = None      # catalogue id of the card shown, where known
    grader: str | None = None       # PSA, CGC, BGS ... where the card is in a slab
    grade: str | None = None        # the grade printed on the slab label
    graded: bool = False
    lot: bool = False
    listing_title: str = ""

    @property
    def quad(self) -> list[list[float]] | None:
        return self.quads[0] if self.quads else None


def fetch_photos(root: Path) -> Path:
    return Path(
        snapshot_download(
            PHOTOS_REPO, repo_type="dataset", local_dir=root / "photos", max_workers=2,
        )
    )


def _value(raw):
    """The metadata files store everything as text, including None and False."""
    if raw is None:
        return None
    text = str(raw).strip()
    return None if text in ("", "None", "nan") else text


def _flag(raw) -> bool:
    return str(raw).strip().lower() == "true"


def _structured(raw) -> list[dict]:
    """A column holding a list of dicts, written as JSON or as a Python repr."""
    if isinstance(raw, list):
        return raw
    text = _value(raw)
    if not text:
        return []
    for parse in (json.loads, literal_eval):
        try:
            parsed = parse(text)
        except (ValueError, SyntaxError):
            continue
        return parsed if isinstance(parsed, list) else []
    return []


def _quads_of(row: dict) -> list[list[list[float]]]:
    """Corner quads, from whichever field this subset keeps them in."""
    quads = []
    if row.get("quad"):
        quads.append(row["quad"])
    for key in ("teacher_cards", "cards"):
        for entry in _structured(row.get(key)):
            if entry.get("kind") not in (None, "card"):
                continue
            if entry.get("quad"):
                quads.append(entry["quad"])
    return quads


def photos(root: Path, subset: str) -> list[Photo]:
    if subset not in SUBSETS:
        raise ValueError(f"subset must be one of {SUBSETS}, not {subset!r}")
    folder = root / "photos" / "data" / subset
    out: list[Photo] = []
    for line in (folder / "metadata.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        card_id = _value(row.get("card_id"))
        if card_id is None:
            for entry in _structured(row.get("cards")):
                if entry.get("kind") == "card" and entry.get("card_id"):
                    card_id = str(entry["card_id"])
                    break
        grader = _value(row.get("grader"))
        out.append(
            Photo(
                file_name=row["file_name"],
                subset=subset,
                split=_value(row.get("split")) or "none",
                image_path=folder / row["file_name"],
                quads=_quads_of(row),
                card_id=card_id,
                grader=grader.upper() if grader else None,
                grade=_value(row.get("grade")),
                graded=_flag(row.get("graded")) or grader is not None,
                lot=_flag(row.get("lot")),
                listing_title=_value(row.get("listing_title")) or "",
            )
        )
    return out
