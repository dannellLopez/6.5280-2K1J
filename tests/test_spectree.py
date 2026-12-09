import time

from cloudpac.spectree import PredictionTree, edge_key
from cloudpac.sources.stub_pacman import StubPacman


def test_edge_key_sorts():
    assert edge_key([3, 1]) == (1, 3)
    assert edge_key(frozenset({2})) == (2,)


def test_promote_keeps_warm_subtree():
    game = StubPacman()
    branches = [(1,), (2,), ()]
    tree = PredictionTree(branches=branches, max_depth=2, max_nodes=20)
    rgb = game.render()
    tree.reset(game.snapshot(), rgb, game.tick)

    expand = tree.expand(
        game, order=[0, 1, 2], budget_ms=50_000, cutoff=time.monotonic() + 10,
    )
    assert expand["expanded"] >= 3
    assert (1,) in tree.root.children
    left = tree.root.children[(1,)]
    # Deepen under Left if budget allowed.
    assert tree.nodes >= 4

    rgb2, hit = tree.advance(game, [1])
    assert hit is True
    assert tree.root.edge == ()
    # Former depth-2 under Left are now depth-1.
    assert all(child.depth == 1 for child in tree.root.children.values())
    assert rgb2.shape == rgb.shape


def test_miss_resets_tree():
    game = StubPacman()
    tree = PredictionTree(branches=[(1,), (2,)], max_depth=1, max_nodes=8)
    tree.reset(game.snapshot(), game.render(), game.tick)
    tree.expand(game, budget_ms=50_000, cutoff=time.monotonic() + 10)
    before = tree.nodes
    _, hit = tree.advance(game, [3])  # not a child edge
    assert hit is False
    assert tree.nodes == 1
    assert before >= 1


def test_parallel_expand_hook_attaches_children():
    """Sources may return parallel expand results; tree must attach them."""
    game = StubPacman()
    tree = PredictionTree(branches=[(1,), (2,), ()], max_depth=1, max_nodes=8)
    rgb = game.render()
    tree.reset(game.snapshot(), rgb, game.tick)
    parent = tree.root

    def fake_parallel(snapshot, edges):
        out = []
        for edge in edges:
            game.restore(snapshot)
            game.step(edge)
            out.append((edge, game.snapshot(), game.render().copy(), game.tick))
        game.restore(parent.snapshot)
        return out

    game.expand_edges_parallel = fake_parallel  # type: ignore[method-assign]
    result = tree.expand(game, budget_ms=50_000, cutoff=time.monotonic() + 10, max_new=3)
    assert result["expanded"] == 3
    assert set(tree.root.children) == {(1,), (2,), ()}


def test_expand_completes_each_level_before_the_next():
    game = StubPacman()
    tree = PredictionTree(branches=[(1,), (2,)], max_depth=3, max_nodes=15)
    tree.reset(game.snapshot(), game.render(), game.tick)
    partial = tree.expand(game, budget_ms=1000, cutoff=time.monotonic() + 2, max_new=5)
    assert [node.depth for node in partial['new_nodes']] == [1, 1, 2, 2, 2]

    remainder = tree.expand(game, budget_ms=1000, cutoff=time.monotonic() + 2)
    assert [node.depth for node in remainder['new_nodes']] == [2] + [3] * 8
    assert tree.summary()['depths'] == {0: 1, 1: 2, 2: 4, 3: 8}
