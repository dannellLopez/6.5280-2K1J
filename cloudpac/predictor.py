"""Lightweight next-input predictor for speculative previews.

Ranks candidate one-tick button sets by a sticky Markov model over the last
applied held-button set. No offline training — counts update online from the
authoritative session. Used to spend limited preview budget on the most likely
alternatives first.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping, Sequence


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


_OPPOSITE = {"up": "down", "down": "up", "left": "right", "right": "left"}


class PacmanPredictor:
    """Direction-persistence prior for Pac-Man-style input.

    The player keeps holding the direction Pac-Man is travelling, turns at a
    junction, and rarely reverses. Weights, before normalising over the candidates:

    ====================  =====================================================
    holding a direction   keep it > turn (perpendicular) > release > reverse
    released (neutral)    stay neutral > resume the last heading > turn > reverse
    ====================  =====================================================

    `legal` is optional. When the frame source can say which directions are not
    blocked by a wall (`FrameSource.legal_buttons`), wall moves are dropped,
    turns are boosted at a junction (a turn is open) and a blocked keep is
    discounted. Without it the same ordering applies from persistence alone, which
    is all that is available from a raw emulator frame.

    Nothing is learned: the prior is fixed, so it behaves the same from tick zero.
    """

    def __init__(
        self,
        directions: Mapping[int, str],
        *,
        legal: Callable[[], Collection[int] | None] | None = None,
        keep: float = 0.70,
        turn: float = 0.12,
        reverse: float = 0.03,
        release: float = 0.06,
        stay: float = 0.45,
        resume: float = 0.25,
        other: float = 0.01,
        junction_boost: float = 2.5,
        wall: float = 0.02,
        blocked_keep: float = 0.5,
    ) -> None:
        self.directions = {int(b): str(name).casefold() for b, name in directions.items()}
        unknown = set(self.directions.values()) - set(_OPPOSITE)
        if unknown:
            raise ValueError(f"unknown directions: {sorted(unknown)}")
        self._by_name = {name: b for b, name in self.directions.items()}
        self.legal = legal
        self.keep, self.turn, self.reverse, self.release = keep, turn, reverse, release
        self.stay, self.resume, self.other = stay, resume, other
        self.junction_boost, self.wall, self.blocked_keep = junction_boost, wall, blocked_keep
        self._last: frozenset[int] = frozenset()
        self._heading: str | None = None  # last direction held, kept through a release
        self.observations = 0

    @classmethod
    def from_catalog(cls, catalog, **kwargs) -> PacmanPredictor:
        """Map the catalog's Up/Down/Left/Right buttons; other buttons are 'other'."""
        names = {b.id: b.label.casefold() for b in catalog.buttons if b.label.casefold() in _OPPOSITE}
        return cls(names, **kwargs)

    def _directions_of(self, held) -> list[str]:
        return sorted(self.directions[b] for b in held if b in self.directions)

    def observe(self, held: Sequence[int] | frozenset[int]) -> None:
        self._last = _key(held)
        heading = self._directions_of(self._last)
        if heading:
            # Several directions at once: stay on the old heading when it is among them.
            self._heading = self._heading if self._heading in heading else heading[0]
        self.observations += 1

    def _legal_names(self) -> set[str] | None:
        if self.legal is None:
            return None
        try:
            ids = self.legal()
        except Exception:  # a flaky source must never break prediction
            return None
        if ids is None:
            return None
        return {self.directions[b] for b in ids if b in self.directions}

    def _weights(self, candidates: list[frozenset[int]]) -> list[float]:
        holding = self._directions_of(self._last)
        held = holding[0] if len(holding) == 1 else None  # a clear single direction
        heading = held or self._heading
        legal = self._legal_names()
        turns = [d for d in _OPPOSITE if heading and d not in (heading, _OPPOSITE[heading])]
        at_junction = legal is not None and any(d in legal for d in turns)
        weights = []
        for cand in candidates:
            names = self._directions_of(cand)
            if len(names) != 1 or len(cand) != 1:
                weights.append(self.stay if not cand and held is None else
                               self.release if not cand else self.other)
                continue
            d = names[0]
            if held is not None:
                if d == held:
                    w = self.keep * (self.blocked_keep if legal is not None and d not in legal else 1.0)
                elif d == _OPPOSITE[held]:
                    w = self.reverse
                else:
                    w = self.turn * (self.junction_boost if at_junction else 1.0)
            elif heading is None:
                w = 0.15
            elif d == heading:
                w = self.resume
            elif d == _OPPOSITE[heading]:
                w = self.reverse
            else:
                w = self.turn * (self.junction_boost if at_junction else 1.0)
            if legal is not None and d not in legal and d != held:
                w *= self.wall  # a move into a wall cannot happen
            weights.append(w)
        return weights

    def probability(self, candidate: Sequence[int] | frozenset[int], candidates: Sequence[Sequence[int]]) -> float:
        keys = [_key(c) for c in candidates]
        target = _key(candidate)
        if target not in keys:
            return 0.0
        weights = self._weights(keys)
        total = sum(weights)
        return weights[keys.index(target)] / total if total else 1.0 / len(keys)

    def rank(self, candidates: Sequence[Sequence[int]]) -> list[tuple[int, float]]:
        keys = [_key(c) for c in candidates]
        weights = self._weights(keys)
        total = sum(weights) or 1.0
        scored = [(i, w / total) for i, w in enumerate(weights)]
        scored.sort(key=lambda item: (-item[1], item[0]))
        return scored

    def summary(self) -> dict:
        return {
            "observations": self.observations,
            "heading": self._heading,
            "last": sorted(self._last),
            "wall_info": self.legal is not None,
        }


class PredictionStats:
    """How often the predictor's ranking put the input that really happened first.

    `rank` is the 0-based position of the actual input in the predictor's order
    over the preview branches, or None when no branch covered it. Samples where
    the held buttons changed are tracked separately because holding the same
    direction is easy for every predictor.
    """

    def __init__(self) -> None:
        self.total = self.changes = 0
        self.top1 = self.top3 = self.changes_top1 = self.changes_top3 = self.uncovered = 0

    def record(self, rank: int | None, *, changed: bool) -> None:
        self.total += 1
        self.changes += changed
        if rank is None:
            self.uncovered += 1
            return
        self.top1 += rank == 0
        self.top3 += rank < 3
        if changed:
            self.changes_top1 += rank == 0
            self.changes_top3 += rank < 3

    def summary(self) -> dict:
        def rate(n, d):
            return round(n / d, 4) if d else None
        return {
            "inputs": self.total, "changes": self.changes, "uncovered": self.uncovered,
            "top1_rate": rate(self.top1, self.total), "top3_rate": rate(self.top3, self.total),
            "changes_top1_rate": rate(self.changes_top1, self.changes),
            "changes_top3_rate": rate(self.changes_top3, self.changes),
        }


PREDICTORS = ("markov", "pacman")


def make_predictor(kind: str, catalog, *, legal=None):
    """Build the named predictor. `legal` is an optional wall-info callable."""
    if kind == "markov":
        return InputPredictor()
    if kind == "pacman":
        return PacmanPredictor.from_catalog(catalog, legal=legal)
    raise ValueError(f"unknown predictor {kind!r}; choose from {', '.join(PREDICTORS)}")
