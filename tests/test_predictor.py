from cloudpac.predictor import InputPredictor


def test_sticky_prefers_last_input_among_candidates():
    pred = InputPredictor(sticky=0.5, prior=1.0)
    for _ in range(10):
        pred.observe([1])
    candidates = [(2,), (1,), (3,), ()]
    ranked = pred.rank(candidates)
    assert ranked[0][0] == 1  # catalog index of (1,)
    assert ranked[0][1] > ranked[1][1]


def test_markov_learns_transition():
    pred = InputPredictor(sticky=0.0, prior=0.1)
    # From holding 1, always go to 2. End on {1}.
    for _ in range(20):
        pred.observe([1])
        pred.observe([2])
        pred.observe([1])
    ranked = pred.rank([(3,), (2,), ()])
    assert ranked[0][0] == 1  # (2,)
    assert pred.probability((2,), [(3,), (2,), ()]) > pred.probability((3,), [(3,), (2,), ()])


def test_uniform_when_cold():
    pred = InputPredictor(sticky=0.0, prior=1.0)
    candidates = [(1,), (2,), ()]
    probs = [pred.probability(c, candidates) for c in candidates]
    assert abs(sum(probs) - 1.0) < 1e-9
    assert max(probs) - min(probs) < 1e-9
