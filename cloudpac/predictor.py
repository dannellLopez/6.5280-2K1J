"""Lightweight next-input predictor for speculative previews.

Ranks candidate one-tick button sets by a sticky Markov model over the last
applied held-button set. No offline training — counts update online from the
authoritative session. Used to spend limited preview budget on the most likely
alternatives first.
"""

from __future__ import annotations

from collections.abc import Sequence


def _key(buttons: Sequence[int] | frozenset[int]) -> frozenset[int]:
    return frozenset(int(b) for b in buttons)


class InputPredictor:
    """P(next | last) with Laplace smoothing, mixed with a sticky prior."""

    def __init__(self, *, sticky: float = 0.35, prior: float = 1.0) -> None:
        if not 0.0 <= sticky <= 1.0:
            raise ValueError("sticky must be in [0, 1]")
        if prior <= 0:
            raise ValueError("prior must be positive")
        self.sticky = float(sticky)
        self.prior = float(prior)
        self._counts: dict[frozenset[int], dict[frozenset[int], float]] = {}
        self._last: frozenset[int] = frozenset()
        self.observations = 0

    def observe(self, held: Sequence[int] | frozenset[int]) -> None:
        nxt = _key(held)
        bucket = self._counts.setdefault(self._last, {})
        bucket[nxt] = bucket.get(nxt, 0.0) + 1.0
        self._last = nxt
        self.observations += 1

    def probability(self, candidate: Sequence[int] | frozenset[int], candidates: Sequence[Sequence[int]]) -> float:
        """Probability of `candidate` among `candidates` given the last observe."""
        keys = [_key(c) for c in candidates]
        if not keys:
            return 0.0
        target = _key(candidate)
        if target not in keys:
            return 0.0

        bucket = self._counts.get(self._last, {})
        weights = [bucket.get(k, 0.0) + self.prior for k in keys]
        total = sum(weights)
        markov = weights[keys.index(target)] / total if total else 1.0 / len(keys)

        sticky = 1.0 if target == self._last else 0.0
        # If last is not among candidates (e.g. multi-button hold), sticky mass
        # goes to the release branch when present, else stays on Markov only.
        if self._last not in keys:
            sticky = 1.0 if target == frozenset() and frozenset() in keys else 0.0
            if sticky == 0.0:
                return markov
        return (1.0 - self.sticky) * markov + self.sticky * sticky

    def rank(self, candidates: Sequence[Sequence[int]]) -> list[tuple[int, float]]:
        """Return (catalog_index, probability) sorted by probability descending."""
        scored = [(i, self.probability(c, candidates)) for i, c in enumerate(candidates)]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def summary(self) -> dict:
        return {
            "observations": self.observations,
            "sticky": self.sticky,
            "states": len(self._counts),
            "last": sorted(self._last),
        }
