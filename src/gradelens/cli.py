"""python -m gradelens.cli fetch | scan | evaluate"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2

from . import data, evaluate, identify, pipeline


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="gradelens", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    commands.add_parser("fetch", help="download both public datasets")

    scan = commands.add_parser("scan", help="read one photograph end to end")
    scan.add_argument("photograph", type=Path)
    scan.add_argument("--slab", action="store_true", help="expect a graded slab label")

    score = commands.add_parser("evaluate", help="score the pipeline against the labels")
    score.add_argument("--subset", action="append", choices=list(data.SUBSETS))
    score.add_argument("--limit", type=int, default=None)
    score.add_argument("--split", default="test", choices=["train", "val", "test", "all"])

    for sub in (scan, score):
        sub.add_argument("--data", type=Path, default=Path("data/raw"))
        sub.add_argument("--reports", type=Path, default=Path("reports"))

    args = parser.parse_args(argv)

    if args.command == "fetch":
        root = Path("data/raw")
        print("catalogue:", data.fetch_catalogue(root))
        print("photographs:", data.fetch_photos(root))
        return 0

    if args.command == "scan":
        image = cv2.imread(str(args.photograph))
        if image is None:
            parser.error(f"could not read {args.photograph}")
        cards = data.catalogue(args.data)
        embedder = identify.Embedder()
        index = identify.Index.build(cards, embedder, cache=args.data / "catalogue_vectors.npz")
        result = pipeline.process(image, index, embedder, expect_slab=args.slab)
        print(json.dumps(_as_json(result), indent=2))
        return 0

    subsets = tuple(args.subset or data.SUBSETS)
    path = evaluate.write_report(args.data, subsets, args.reports, args.limit, args.split)
    print("wrote", path)
    return 0


def _as_json(result: pipeline.Result) -> dict:
    centring = result.centring
    return {
        "decision": result.decision,
        "reasons": result.reasons,
        "notes": result.notes,
        "label": result.label,
        "card": {
            "id": result.card_id,
            "name": result.card_name,
            "number": result.card_number,
        },
        "slab": {"grader": result.grader, "grade": result.grade},
        "centring": None
        if centring is None
        else {
            "reading": centring.describe(),
            "max_grade_allowed": centring.max_grade,
            "measurements_agreed": centring.agreed,
        },
        "confidence": {
            "detection": round(result.detection_confidence, 3),
            "identity": round(result.identity_confidence, 3),
        },
        "shortlist": [
            {"id": c.card_id, "name": c.name, "score": round(c.score, 3)}
            for c in result.shortlist
        ],
    }


if __name__ == "__main__":
    raise SystemExit(main())
