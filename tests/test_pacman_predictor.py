import asyncio
import random

import pytest

from cloudpac.controls import HOLD_MANY, Button, Controls
from cloudpac.predictor import (
    InputPredictor, PacmanPredictor, PredictionStats, make_predictor,
)
from cloudpac.sources import stub_pacman
from cloudpac.sources.stub_pacman import StubPacman

# mGBA numbering: four directions plus two face buttons, as the real ROM advertises.
UP, DOWN, LEFT, RIGHT, A, B = 64, 128, 32, 16, 1, 2
CATALOG = Controls(HOLD_MANY, (
    Button(UP, "Up", ("up",)), Button(DOWN, "Down", ("down",)),
    Button(LEFT, "Left", ("left",)), Button(RIGHT, "Right", ("right",)),
    Button(A, "A", ("x",)), Button(B, "B", ("z",)),
))
BRANCHES = [(UP,), (DOWN,), (LEFT,), (RIGHT,), ()]
NAMES = {UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right", (): "none"}


def probabilities(predictor, candidates=BRANCHES):
    return {NAMES[c[0] if c else ()]: p for i, p in predictor.rank(candidates) for c in [candidates[i]]}


def order(predictor, candidates=BRANCHES):
    return [NAMES[candidates[i][0] if candidates[i] else ()] for i, _ in predictor.rank(candidates)]


def pacman(legal=None):
    return make_predictor("pacman", CATALOG, legal=legal)


def test_holding_a_direction_ranks_keep_then_turns_then_release_then_reverse():
    predictor = pacman()
    predictor.observe((RIGHT,))
    assert order(predictor)[0] == "right"
    p = probabilities(predictor)
    assert p["right"] > p["up"] == p["down"] > p["none"] > p["left"]
    assert sum(p.values()) == pytest.approx(1.0)


def test_after_release_neutral_stays_then_resumes_the_heading():
    predictor = pacman()
    predictor.observe((LEFT,))
    predictor.observe(())
    p = probabilities(predictor)
    assert order(predictor)[:2] == ["none", "left"]
    assert p["up"] == p["down"] > p["right"]  # turns beat reversing


def test_the_heading_survives_a_release_and_updates_on_a_new_direction():
    predictor = pacman()
    predictor.observe((UP,))
    for _ in range(3):
        predictor.observe(())
    assert order(predictor)[1] == "up"
    predictor.observe((LEFT,))
    assert order(predictor)[0] == "left"


def test_cold_start_prefers_turns_over_reversing_unlike_markov():
    markov, pac = InputPredictor(), pacman()
    for predictor in (markov, pac):
        predictor.observe((RIGHT,))
    m, p = probabilities(markov), probabilities(pac)
    assert m["up"] == m["left"]  # the Markov prior cannot tell a turn from a reverse
    assert p["up"] > p["left"]


def test_wall_moves_are_dropped_in_a_corridor():
    predictor = pacman(legal=lambda: {LEFT, RIGHT})
    predictor.observe((RIGHT,))
    p = probabilities(predictor)
    assert order(predictor)[0] == "right"
    assert p["up"] < 0.01 and p["down"] < 0.01
    assert p["left"] > p["up"]  # reversing is legal, so it outranks a wall


def test_turns_are_boosted_at_a_junction_but_only_the_open_one():
    corridor = pacman(legal=lambda: {LEFT, RIGHT})
    junction = pacman(legal=lambda: {LEFT, RIGHT, UP})
    for predictor in (corridor, junction):
        predictor.observe((RIGHT,))
    p = probabilities(junction)
    assert p["up"] > probabilities(corridor)["up"] * 10
    assert p["up"] > p["left"] > p["down"]
    assert p["right"] > p["up"]  # keeping the direction is still most likely


def test_holding_into_a_wall_discounts_keep_and_favours_the_open_turn():
    free = pacman(legal=lambda: {UP, LEFT, RIGHT})
    blocked = pacman(legal=lambda: {UP, LEFT})
    for predictor in (free, blocked):
        predictor.observe((RIGHT,))
    assert probabilities(blocked)["right"] < probabilities(free)["right"]
    assert probabilities(blocked)["up"] > probabilities(free)["up"]


def test_without_wall_info_the_ranking_uses_persistence_only():
    for legal in (None, lambda: None):
        predictor = pacman(legal=legal)
        predictor.observe((DOWN,))
        p = probabilities(predictor)
        assert order(predictor)[0] == "down" and p["left"] == p["right"]
        assert predictor.summary()["wall_info"] is (legal is not None)


def test_a_failing_wall_source_never_breaks_prediction():
    def broken():
        raise RuntimeError("emulator went away")
    predictor = pacman(legal=broken)
    predictor.observe((UP,))
    assert order(predictor)[0] == "up"


def test_non_direction_buttons_get_a_small_fixed_weight():
    candidates = [(RIGHT,), (A,), (A, B), ()]
    predictor = pacman()
    predictor.observe((RIGHT,))
    p = [prob for _, prob in sorted(predictor.rank(candidates))]
    assert predictor.rank(candidates)[0][0] == 0
    assert min(p) > 0 and sum(p) == pytest.approx(1.0)


def test_probability_matches_rank_and_unlisted_candidates_are_impossible():
    predictor = pacman()
    predictor.observe((LEFT,))
    ranked = dict(predictor.rank(BRANCHES))
    for i, candidate in enumerate(BRANCHES):
        assert predictor.probability(candidate, BRANCHES) == pytest.approx(ranked[i])
    assert predictor.probability((A,), BRANCHES) == 0.0


def test_two_directions_at_once_keep_the_previous_heading():
    predictor = pacman()
    predictor.observe((UP,))
    predictor.observe((UP, RIGHT))
    assert predictor.summary()["heading"] == "up"
    predictor.observe((LEFT, RIGHT))
    assert predictor.summary()["heading"] == "left"


def test_factory_and_validation():
    assert isinstance(make_predictor("markov", CATALOG), InputPredictor)
    assert isinstance(make_predictor("pacman", CATALOG), PacmanPredictor)
    with pytest.raises(ValueError):
        make_predictor("oracle", CATALOG)
    with pytest.raises(ValueError):
        PacmanPredictor({1: "sideways"})
    # Only labelled directions are mapped; face buttons are not.
    assert PacmanPredictor.from_catalog(CATALOG).directions == {
        UP: "up", DOWN: "down", LEFT: "left", RIGHT: "right"}


def stub_walk(kind, ticks=1500, seed=3, player="maze"):
    """Drive the stub with a simulated player and score the predictor's ranking.

    "random" picks any of the five branches. "maze" follows the maze: it holds a
    direction, and when the hold ends it takes an open turn (reversing 10% of the
    time), which is the behaviour the Pac-Man predictor assumes. The same seed
    gives both predictors the same inputs.
    """
    game = StubPacman()
    cat = game.controls()
    branches = [(b.id,) for b in cat.buttons] + [()]
    opposite = {stub_pacman.BTN_UP: stub_pacman.BTN_DOWN, stub_pacman.BTN_DOWN: stub_pacman.BTN_UP,
                stub_pacman.BTN_LEFT: stub_pacman.BTN_RIGHT, stub_pacman.BTN_RIGHT: stub_pacman.BTN_LEFT}
    rng, held, left = random.Random(seed), (), 0
    stats = PredictionStats()
    predictor = make_predictor(kind, cat, legal=game.legal_buttons)
    previous = frozenset()
    for _ in range(ticks):
        if left <= 0:
            left = rng.randint(3, 14)
            if player == "random":
                held = rng.choice(branches)
            else:
                legal = sorted(game.legal_buttons())
                back = opposite.get(held[0]) if held else None
                turns = [b for b in legal if b != back and (not held or b != held[0])]
                held = ((back,) if back in legal and rng.random() < 0.1 or not turns
                        else (rng.choice(turns),))
        left -= 1
        actual = tuple(sorted(held))
        ranked = [i for i, _ in predictor.rank(branches)]
        stats.record(ranked.index(branches.index(actual)), changed=frozenset(held) != previous)
        previous = frozenset(held)
        predictor.observe(held)
        game.step(held)
    return stats.summary()


def test_pacman_predictor_beats_markov_on_a_maze_following_player():
    markov, pac = stub_walk("markov"), stub_walk("pacman")
    # Turns are where the models differ: only the Pac-Man one knows which are open.
    assert pac["changes_top3_rate"] > markov["changes_top3_rate"] + 0.1
    assert pac["top3_rate"] >= markov["top3_rate"]


def test_pacman_predictor_is_not_worse_when_the_player_ignores_the_maze():
    markov, pac = stub_walk("markov", player="random"), stub_walk("pacman", player="random")
    assert pac["top3_rate"] >= markov["top3_rate"] - 0.05


def test_stub_legal_buttons_match_the_maze():
    game = StubPacman()
    ids = {b.id for b in game.controls().buttons}
    for _ in range(80):
        legal = game.legal_buttons()
        assert legal <= ids and legal  # always at least one way out
        row, col = game._s.pac
        for button, action in stub_pacman._BUTTON_ACTION.items():
            dr, dc = stub_pacman.DELTAS[action]
            assert (button in legal) == stub_pacman._open(row + dr, col + dc)
        game.step([stub_pacman.BTN_LEFT if _ % 20 < 10 else stub_pacman.BTN_UP])
    assert game.legal_buttons() is not None


def test_prediction_stats_count_changes_and_uncovered_separately():
    stats = PredictionStats()
    stats.record(0, changed=False)
    stats.record(2, changed=True)
    stats.record(4, changed=True)
    stats.record(None, changed=True)
    s = stats.summary()
    assert (s["inputs"], s["changes"], s["uncovered"]) == (4, 3, 1)
    assert s["top1_rate"] == 0.25 and s["top3_rate"] == 0.5
    assert s["changes_top1_rate"] == 0.0 and s["changes_top3_rate"] == pytest.approx(1 / 3, abs=1e-3)
    assert PredictionStats().summary()["top1_rate"] is None


def test_server_selects_the_predictor_and_reports_it():
    from cloudpac.client import StreamClient
    from cloudpac.server import StreamServer

    with pytest.raises(ValueError):
        StreamServer(StubPacman, predictor="oracle")

    async def scenario(kind):
        server = StreamServer(StubPacman, host="127.0.0.1", port=0, fps=30,
                              speculative_branches=5, predictor=kind)
        await server.start()
        client = StreamClient("127.0.0.1", server.port)
        params = await client.connect()
        task = asyncio.create_task(client.run())
        await asyncio.sleep(0.3)
        client.send_buttons([2])
        await asyncio.sleep(0.5)
        previews = client.stats.previews_received
        await client.close()
        task.cancel()
        await server.stop()
        return params, previews

    for kind in ("markov", "pacman"):
        params, previews = asyncio.run(scenario(kind))
        assert params["predictor"] == kind
        assert previews > 0


def test_preview_order_follows_the_pacman_ranking():
    from cloudpac.server import StreamServer

    server = StreamServer(StubPacman, preview_order="probability")
    predictor = pacman()
    predictor.observe((LEFT,))
    assert server._preview_order(BRANCHES, 0, predictor)[0] == BRANCHES.index((LEFT,))
