"""Which card is this? Visual similarity search over the catalogue.

A grading company receives a photograph and must say, before anything else,
exactly which print it is looking at - 4,033 candidates here, hundreds of
thousands in the real catalogue, many of them reprints of one another that
differ only in a set symbol. Text alone cannot do it: the name is shared across
printings and the collector number is small, often glared out, sometimes behind
plastic. The picture alone cannot do it either: reprints look the same.

So both are used. A vision-language embedding ranks the catalogue by how the
card looks, then the text read off the card re-ranks that shortlist. The score
that comes out is what decides whether a person needs to look.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MODEL_NAME = "openai/clip-vit-base-patch32"
SHORTLIST = 20
# How much a name agreeing with the catalogue entry lifts a candidate.
NAME_WEIGHT = 0.25
NUMBER_WEIGHT = 0.20


@dataclass(frozen=True)
class Candidate:
    card_id: str
    name: str
    number: str
    visual_score: float     # cosine similarity, 0-1
    score: float            # after the text re-rank


@dataclass(frozen=True)
class Identification:
    candidates: list[Candidate]
    confidence: float       # how far clear the winner is

    @property
    def best(self) -> Candidate | None:
        return self.candidates[0] if self.candidates else None


class Embedder:
    """CLIP image embeddings, loaded once and reused."""

    def __init__(self, model_name: str = MODEL_NAME) -> None:
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self._torch = torch
        self._model = CLIPModel.from_pretrained(model_name, use_safetensors=True).eval()
        self._processor = CLIPProcessor.from_pretrained(model_name)

    def __call__(self, images: list[np.ndarray], batch_size: int = 16) -> np.ndarray:
        """Embed BGR images; returns unit-length row vectors."""
        from PIL import Image

        vectors = []
        for start in range(0, len(images), batch_size):
            batch = [
                Image.fromarray(image[:, :, ::-1]) for image in images[start : start + batch_size]
            ]
            inputs = self._processor(images=batch, return_tensors="pt")
            with self._torch.no_grad():
                features = self._model.get_image_features(**inputs)
            features = features / features.norm(dim=-1, keepdim=True)
            vectors.append(features.cpu().numpy().astype("float32"))
        return np.concatenate(vectors) if vectors else np.zeros((0, 512), "float32")


class Index:
    """The catalogue, searchable by how a card looks.

    Exact inner-product search over unit vectors, which for a catalogue this
    size is one matrix multiply and finishes in milliseconds. An approximate
    index (FAISS, or a vector database) is what this becomes at the scale of a
    whole hobby; it is not what it should be at seventeen thousand cards.
    """

    def __init__(self, vectors: np.ndarray, cards: list) -> None:
        self.cards = cards
        self.vectors = np.ascontiguousarray(vectors, dtype="float32")

    @classmethod
    def build(cls, cards: list, embedder: "Embedder", cache: Path | None = None) -> "Index":
        import cv2

        if cache is not None and cache.exists():
            stored = np.load(cache, allow_pickle=True)
            if list(stored["ids"]) == [c.card_id for c in cards]:
                return cls(stored["vectors"], cards)
        images, kept = [], []
        for card in cards:
            image = cv2.imread(str(card.image_path))
            if image is not None:
                images.append(image)
                kept.append(card)
        vectors = embedder(images)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez(cache, vectors=vectors, ids=np.array([c.card_id for c in kept]))
        return cls(vectors, kept)

    def search(self, vector: np.ndarray, k: int = SHORTLIST) -> list[Candidate]:
        scores = self.vectors @ np.asarray(vector, dtype="float32").reshape(-1)
        k = min(k, scores.shape[0])
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        out = []
        for position in top:
            card = self.cards[int(position)]
            similarity = float((scores[position] + 1) / 2)   # cosine in [-1,1] -> [0,1]
            out.append(Candidate(card.card_id, card.name, card.number, similarity, similarity))
        return out


def _normalise(text: str) -> str:
    return "".join(ch for ch in text.lower() if ch.isalnum())


def rerank(candidates: list[Candidate], name: str, number: str) -> Identification:
    """Let the text read off the card move the shortlist around."""
    read_name, read_number = _normalise(name), _normalise(number)
    scored = []
    for candidate in candidates:
        score = candidate.visual_score
        if read_name and _normalise(candidate.name) == read_name:
            score += NAME_WEIGHT
        if read_number and _normalise(candidate.number) == read_number:
            score += NUMBER_WEIGHT
        scored.append(
            Candidate(candidate.card_id, candidate.name, candidate.number,
                      candidate.visual_score, score)
        )
    scored.sort(key=lambda c: c.score, reverse=True)
    confidence = _margin(scored)
    return Identification(scored, confidence)


def _margin(scored: list[Candidate]) -> float:
    """Confidence is how far the winner is clear of the runner-up.

    An absolute similarity says little - every Pokemon card looks like a Pokemon
    card. What matters is whether anything else came close.
    """
    if not scored:
        return 0.0
    best = scored[0].score
    if len(scored) == 1:
        return float(min(1.0, best))
    gap = best - scored[1].score
    return float(max(0.0, min(1.0, best * min(1.0, gap / 0.08))))
