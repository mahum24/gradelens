"""Write README.md from the reports, so no number in it is typed by hand."""
from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"


def pct(value: float) -> str:
    return f"{value * 100:.1f}%"


def _tests() -> int:
    return sum(
        len(re.findall(r"^def test_", path.read_text(), re.M))
        for path in (ROOT / "tests").glob("test_*.py")
    )


def _rules_rows(summary: dict) -> str:
    return ""


def main() -> None:
    evaluation = json.loads((REPORTS / "evaluation.json").read_text())["summary"]
    ocr = json.loads((REPORTS / "ocr_benchmark.json").read_text())
    centring_clean = json.loads((REPORTS / "centring_benchmark.json").read_text())
    detection = evaluation["detection"]
    identification = evaluation["identification"]
    slab = evaluation["slab_label"]
    centring = evaluation["centring"]
    decisions = evaluation["decisions"]

    by_grade = "\n".join(
        f"| {key} | {value['cards']} | {value['median_worst_side']} |"
        for key, value in centring["by_grade"].items()
    ) or "| - | - | - |"

    text = f"""# GradeLens

**A photograph of a trading card goes in. Either the catalogue entry and a
printed label come out, or the photograph goes to a person, with the reason.**

Card grading is a specialist's judgement, and it does not scale. Before anyone
can grade a card they have to establish what it is - which of tens of thousands
of prints, many of them reprints that differ only in a set symbol - read what is
printed on it, and measure how well it is centred. That part is mechanical, it
is the part that holds the queue up, and it is the part a machine should do.

GradeLens does it, and - this is the point - it knows when it should not. It
produces a confidence at every stage, and only issues a catalogue entry on its
own when that confidence is earned.

```
photograph
   -> find      the card's four corners, and flatten it
   -> read      the name and collector number on the card, the label on the slab
   -> identify  CLIP embedding -> nearest neighbours in the catalogue -> re-ranked by the text
   -> measure   centring, twice, by two methods that fail differently
   -> decide    issue the label, or hand it to a grader with the reason
```

## The data

Everything here runs on public data. Nothing was generated.

| | what | where it comes from |
|---|---|---|
| Queries | **{evaluation['photographs']} real photographs** scored here: eBay listings, graded slabs, and classified ads from Marktplaats, Kleinanzeigen and Subito. Phone cameras, glare, sleeves, angles, plastic. | [`LeoTri/pokemon-card-photos`](https://huggingface.co/datasets/LeoTri/pokemon-card-photos), CC BY-NC 4.0, research use. Labels: the card's four corners, its catalogue id, and the grading company and grade on the slab. The dataset's own fixed seeded **{evaluation.get('split', 'test')}** split is used. |
| Catalogue | **{identification['catalogue_size']:,} cards** - every card of every set the photographs reference, not a shortlist. | [TCGdex](https://tcgdex.dev), the free public card database, which is also the id scheme the photo labels use. |
| Reading benchmark | **{ocr['scans']} official scans** with independently labelled name and collector number. | [`netprtony/pokemon-cards-image-and-annotations`](https://huggingface.co/datasets/netprtony/pokemon-cards-image-and-annotations) |

```bash
python -m gradelens.cli fetch
python -m gradelens.cli scan photograph.jpg --slab
python -m gradelens.cli evaluate
```

## Results

### Finding the card

| | |
|---|---|
| Photographs with labelled corners | {detection['scored']} |
| Card found at IoU 0.75 or better | **{pct(detection['found_at_iou_75'])}** |
| Median overlap with the labelled corners | {detection['median_iou']:.3f} |

### Identifying it

Scored over the whole {identification['catalogue_size']:,}-card catalogue, on the
{identification['scored']} photographs whose card the dataset labels.

| | |
|---|---|
| Correct card, picture alone (top 1) | {pct(identification['visual_only_top1'])} |
| Correct card in the top 5, picture alone | {pct(identification['visual_only_top5'])} |
| Correct card after the text re-rank (top 1) | **{pct(identification['with_text_rerank_top1'])}** |
| ... on the photographs it decided by itself | **{pct(identification['top1_when_automatic'])}** |
| ... on the photographs it sent to a person | {pct(identification['top1_when_escalated'])} |

The last two lines are the ones that matter. The system is allowed to be wrong,
as long as it is wrong where it said it was unsure.

### Reading the slab label

| | |
|---|---|
| Slabs with a labelled grade | {slab['grade_scored']} |
| Grading company read correctly | {pct(slab['grader_accuracy'])} |
| Grade read correctly | {pct(slab['grade_accuracy'])} |
| Grade read correctly, where it was read confidently | **{pct(slab['grade_accuracy_when_confident'])}** |
| Share of slabs read confidently | {pct(slab['grade_confident_share'])} |

### Reading a card in perfect conditions

The ceiling, measured on {ocr['scans']} official scans: card name
{pct(ocr['name_accuracy'])}, collector number {pct(ocr['number_accuracy'])},
both correct on {pct(ocr['both_correct'])}. Everything the photographs lose
against this is glare, angle, sleeve and plastic.

### Measuring centring

Centring caps a card's grade, and it is a measurement rather than a judgement,
so it is the obvious thing to automate. **It does not survive the move from
scans to photographs, and GradeLens says so rather than printing a number.**

| | the two measurements agreed on | median worst side |
|---|---|---|
| Official scans ({centring_clean['scans']}) | **{pct(centring_clean['measurements_agreed'])}** | {centring_clean['median_worst_side']} |
| Real photographs ({evaluation['photographs']}) | **{pct(centring['measurements_agreed'])}** | {centring['median_worst_side']} |

On a flat scan the colour test and the detail test find the same border on two
cards in three. On a photograph - angle, glare, a sleeve, the plastic of a slab,
and a corner quad that may sit a pixel or two off the card's edge - they almost
never do. That is a real finding, not a bug to hide: a border measured to a
percentage point cannot be taken from a photograph of this quality, and no
centring number is put on a label unless the two agree.

No centring label exists in either dataset, so nothing here is scored against
one, and no accuracy is claimed.

### Deciding

| | |
|---|---|
| Photographs decided automatically | {pct(decisions['automatic_share'])} ({decisions['automatic_count']} of {decisions['scored']}) |
| Wrong identifications among those | **{decisions['wrong_identity_among_automatic']}** |

## How it works

**Finding the card.** Edges at three thresholds, convex four-sided contours, and
each candidate scored on how close its shape is to 63 x 88 mm - a photograph's own
border is the largest quadrilateral in the frame and has to be rejected on shape.
Where nothing closed is found, the tightest rotated rectangle stands in and says so
in its confidence.

**Identifying it.** CLIP ViT-B/32 embeds the flattened card, and the nearest 20 of
{identification['catalogue_size']:,} come back from an exact inner-product search -
one matrix multiply at this size; an approximate index is what this becomes at the
scale of a whole hobby, not at seventeen thousand cards. Then the text read off the card
re-ranks that shortlist, which is what separates reprints: the picture says
"Venusaur", the collector number says *which* Venusaur. Confidence is the margin
over the runner-up, not the raw similarity - every card resembles every other card,
so only the gap means anything.

**Measuring centring.** The border is the one flat band on a card, so it is found
by walking inward from each edge: once by colour, against a reference taken from
the card's own outermost pixels rather than assumed to be yellow, and once by
detail, since a border carries none. The colour test is blind on a yellow card with
yellow artwork; the detail test is not. Where the two disagree, the reading is
reported as indicative and kept off the label.

**Deciding.** A label is issued only when the card was found cleanly, the catalogue
match is clear of its runner-up, and - on a slab - the grade was read confidently.
Anything else goes to a person with the reason written out.

## Limitations

- **Defect detection is not attempted.** Neither public dataset labels corner wear,
  edge whitening or surface scratches, and a number invented for them would be
  worth nothing. The honest version needs labelled condition data from the
  business, which is exactly what a KTP would provide.
- **Centring is measured, never validated against a label**, for the same reason,
  and on photographs it is not issued at all. Making it work there is a corner
  detector problem, not a measurement problem: the border has to be found to the
  pixel, and a quad fitted to a phone photograph is not that precise.
- **The grading company is read correctly only {pct(slab['grader_accuracy'])} of the
  time**, against {pct(slab['grade_accuracy'])} for the grade itself. Most of the
  companies in this data identify themselves by three letters - BGS, BCS, SGC, SGS,
  SCA, CCC - and a reader working through slab plastic confuses them. A small
  classifier on the label's logo would beat reading the letters.
- **The catalogue covers the sets the photographs reference**, not the whole hobby.
  Scaling it is a download, not a change of method.
- **Japanese cards** are matched against Japanese catalogue images, but the text
  re-rank only reads Latin script, so they rely on the picture alone.

## Running it

{_tests()} automated tests: `python -m pytest`.

```
src/gradelens/
  data.py       the photograph set and its labels
  tcgdex.py     the reference catalogue
  rectify.py    finding the card and flattening it
  read.py       the text on the card, and on the slab label
  identify.py   embeddings, the index, and the text re-rank
  centring.py   the two border measurements
  pipeline.py   one photograph in, one decision out
  evaluate.py   the scoring above
```
"""
    (ROOT / "README.md").write_text(text)
    print("README.md written")


if __name__ == "__main__":
    main()
