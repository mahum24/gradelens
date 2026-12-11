"""The reference catalogue: every card in the sets the photographs come from.

A grading company does not hold a shortlist of the cards it expects; it holds
the catalogue, and the answer is somewhere in it next to hundreds of cards that
look almost the same. So the catalogue built here is every card of every set
that appears in the photograph labels - 17,000-odd prints, the right answer
among them along with its reprints, its reverse holos and its set-mates.

TCGdex (tcgdex.dev) is a free, public, unauthenticated card database, and it is
the id scheme the photograph labels use, which is what makes the two line up.
"""
from __future__ import annotations

import json
import re
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

API = "https://api.tcgdex.net/v2"
LOCALES = ("en", "ja")
QUALITY = "low.webp"
TIMEOUT = 30


@dataclass(frozen=True)
class Card:
    card_id: str          # "swsh11-198", the same id the photograph labels use
    image_path: Path
    name: str
    number: str           # the collector number printed on the card
    locale: str

    @property
    def set_code(self) -> str:
        return set_of(self.card_id)


def set_of(card_id: str) -> str:
    return re.sub(r"-[^-]+$", "", card_id)


def _json(url: str):
    with urllib.request.urlopen(url, timeout=TIMEOUT) as response:
        return json.load(response)


def set_listing(set_code: str) -> tuple[str, list[dict]]:
    """Every card in a set, from whichever locale has it."""
    for locale in LOCALES:
        try:
            return locale, _json(f"{API}/{locale}/sets/{set_code}").get("cards", [])
        except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
            continue
    return "", []


def _download(entry: dict, locale: str, folder: Path) -> Path | None:
    path = folder / f"{entry['id']}.webp"
    if path.exists() and path.stat().st_size:
        return path
    image = entry.get("image")
    if not image:
        return None
    try:
        with urllib.request.urlopen(f"{image}/{QUALITY}", timeout=TIMEOUT) as response:
            body = response.read()
    except (urllib.error.HTTPError, urllib.error.URLError, TimeoutError):
        return None
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(body)
    return path


def fetch(set_codes: list[str], root: Path, workers: int = 12) -> list[Card]:
    """Download the catalogue for these sets, and return what we hold."""
    folder = root / "tcgdex"
    folder.mkdir(parents=True, exist_ok=True)
    index_path = folder / "index.json"
    index: dict[str, dict] = (
        json.loads(index_path.read_text()) if index_path.exists() else {}
    )
    for set_code in set_codes:
        if any(entry["set"] == set_code for entry in index.values()):
            continue
        locale, cards = set_listing(set_code)
        if not cards:
            continue
        with ThreadPoolExecutor(workers) as pool:
            paths = list(pool.map(lambda c: _download(c, locale, folder), cards))
        for entry, path in zip(cards, paths):
            if path is None:
                continue
            index[entry["id"]] = {
                "set": set_code,
                "name": entry.get("name") or "",
                "number": str(entry.get("localId") or ""),
                "locale": locale,
                "file": path.name,
            }
        index_path.write_text(json.dumps(index))
    return load(root)


def load(root: Path) -> list[Card]:
    folder = root / "tcgdex"
    index_path = folder / "index.json"
    if not index_path.exists():
        return []
    index = json.loads(index_path.read_text())
    cards = []
    for card_id, entry in sorted(index.items()):
        path = folder / entry["file"]
        if path.exists():
            cards.append(
                Card(card_id, path, entry["name"], entry["number"], entry["locale"])
            )
    return cards
