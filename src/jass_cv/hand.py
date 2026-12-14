"""Hand-level logic on top of raw detections: pick the hand, compare hands, score hands."""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

from jass_cv.cards import RANKS, SUITS, card_by_label
from jass_cv.detector import dedupe_by_card
from jass_cv.schemas import Detection

# With a known hand size, detect with a low confidence and keep the N best (select_hand).
# A normal threshold (0.25) can only drop cards, never bring back one it already cut, so the
# known count could not help with missed cards. Set on principle, not tuned on the test photos.
KNOWN_COUNT_CONF = 0.05


def detection_conf(conf: float, max_cards: int | None) -> float:
    """Confidence threshold for the detector: lower when the number of cards is known."""
    return min(conf, KNOWN_COUNT_CONF) if max_cards else conf


def select_hand(detections: list[Detection], max_cards: int | None = None) -> list[Detection]:
    """One box per card (a deck has no duplicates); if the hand size is known, keep the top N."""
    hand = dedupe_by_card(detections)
    return hand[:max_cards] if max_cards else hand


def sort_cards(labels: Iterable[str]) -> list[str]:
    """Sort like a player would: by suit, then by rank."""

    def key(label: str) -> tuple[int, int]:
        card = card_by_label(label)
        return SUITS.index(card.suit), RANKS.index(card.rank)

    return sorted(set(labels), key=key)


def stable_hand(
    frames: Sequence[Sequence[Detection]], max_cards: int | None = None, min_share: float = 0.5
) -> list[str]:
    """The hand seen over the last few video frames, sorted like a player would.

    A live video flickers: a card is missed in one frame, a wrong guess shows up in the next.
    Voting over the frames gives a hand that only changes when the cards do. A card counts
    if it is in at least `min_share` of the frames. With a known hand size, keep instead
    the N cards seen most often (ties: the higher summed confidence), like `select_hand`.
    """
    seen: Counter[str] = Counter()
    confidence: Counter[str] = Counter()
    for frame in frames:
        for d in dedupe_by_card(list(frame)):
            seen[d.label] += 1
            confidence[d.label] += d.confidence
    if max_cards:
        cards = sorted(seen, key=lambda c: (-seen[c], -confidence[c]))[:max_cards]
    else:
        cards = [c for c, n in seen.items() if n >= min_share * len(frames)]
    return sort_cards(cards)


@dataclass
class HandDiff:
    played: list[str]  # in the previous hand, gone now
    appeared: list[str]  # new now — a recognition error (or a card was picked up)


def diff_hands(before: Iterable[str], after: Iterable[str]) -> HandDiff:
    before, after = set(before), set(after)
    return HandDiff(played=sort_cards(before - after), appeared=sort_cards(after - before))


@dataclass
class HandScore:
    tp: int
    fp: int
    fn: int

    @property
    def exact(self) -> bool:
        return self.fp == 0 and self.fn == 0


def score_hand(predicted: Iterable[str], truth: Iterable[str]) -> HandScore:
    p, t = set(predicted), set(truth)
    return HandScore(tp=len(p & t), fp=len(p - t), fn=len(t - p))
