"""Tests for the per-edge regularity normalization (off-by-default knob).

Idea A of the sampling-invariance line: retain per-edge distances ``d_ij`` on the
graph and divide each edge's Dirichlet penalty by ``d_ij**2`` so the regularity
loss estimates ``|grad phi|**2`` (the form whose value is flat across the sample
size ``n`` and the neighbor count ``k``). These pin the contracts: the graph now
carries aligned per-edge distances; ``regularity_normalization="none"`` (default)
is bit-identical to the historical loss; ``"per_edge"`` matches the manual
``÷ d_ij**2`` formula and requires the distances; the estimator wires it through.
"""

import os
import sys

import numpy as np
import pytest

_EXAMPLES_DIR = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, "examples")
)
if _EXAMPLES_DIR not in sys.path:
    sys.path.insert(0, _EXAMPLES_DIR)

import scipy.sparse as sps  # noqa: E402

from shapediscover.weighted_graph import WeightedGraph, graph_from_pointcloud  # noqa: E402


def _flat_torus(n, seed):
    rng = np.random.default_rng(seed)
    a = rng.random(n) * 2 * np.pi
    b = rng.random(n) * 2 * np.pi
    s = 1 / np.sqrt(2)
    return np.stack([s * np.cos(a), s * np.sin(a), s * np.cos(b), s * np.sin(b)], 1)


def _random_pou(n_cover, n_points, seed):
    """A valid partition of unity: softmax of random logits (columns sum to 1)."""
    rng = np.random.default_rng(seed)
    logits = rng.normal(size=(n_cover, n_points))
    ex = np.exp(logits - logits.max(axis=0, keepdims=True))
    return ex / ex.sum(axis=0, keepdims=True)


def test_graph_carries_aligned_per_edge_distances():
    # graph_from_pointcloud attaches a distance matrix; the coboundary returns
    # per-edge distances aligned to its rows, each equal to ||X_i - X_j||.
    X = _flat_torus(300, 0)
    graph = graph_from_pointcloud(X, n_neighbors=10, algorithm="umap", random_state=0)
    cob, w, d = graph.coboundary_matrix_and_edge_weights()
    assert d is not None
    assert d.shape[0] == w.shape[0] == cob.shape[0]
    assert (d > 0).all()
    # each coboundary row is (+1, -1) on its two endpoints; recover them and check
    endpoints = cob.tocsr().indices.reshape(-1, 2)
    d_manual = np.linalg.norm(X[endpoints[:, 0]] - X[endpoints[:, 1]], axis=1)
    np.testing.assert_allclose(np.sort(d), np.sort(d_manual), rtol=1e-5)
    np.testing.assert_allclose(d, d_manual, rtol=1e-5)


def _reg_loss(graph, pou_np, normalization):
    import torch
    from shapediscover.fuzzy_cover import FuzzyCoverLossFunction

    loss_fn = FuzzyCoverLossFunction(graph, regularity_normalization=normalization)
    pou = torch.tensor(pou_np, dtype=torch.float32)
    return float(loss_fn._regularization_loss(pou).detach())


def test_none_and_per_edge_match_manual_formulas():
    pytest.importorskip("torch")
    X = _flat_torus(300, 1)
    graph = graph_from_pointcloud(X, n_neighbors=10, algorithm="umap", random_state=1)
    cob, w, d = graph.coboundary_matrix_and_edge_weights()
    n_cover = 6
    pou_np = _random_pou(n_cover, X.shape[0], seed=2)

    dphi = (cob @ pou_np.T).T  # (n_cover, n_edges), matches pou @ coboundary.T
    total = w.sum()
    manual_none = float((w * dphi ** 2).sum() / (total * n_cover))
    manual_per_edge = float((w * (dphi / d) ** 2).sum() / (total * n_cover))

    got_none = _reg_loss(graph, pou_np, "none")
    got_per_edge = _reg_loss(graph, pou_np, "per_edge")
    assert got_none == pytest.approx(manual_none, rel=1e-5)
    assert got_per_edge == pytest.approx(manual_per_edge, rel=1e-5)
    # the two are genuinely different (distances are O(0.1), so ÷d^2 rescales)
    assert abs(got_per_edge - got_none) / got_none > 0.1


def test_per_edge_unit_matches_manual_and_differs_from_per_edge():
    # per_edge_unit is the ÷ d^2 gradient normalization with a UNIT edge measure:
    # drop w_ij, average over edges. On UMAP (w_ij != 1) it differs from per_edge.
    pytest.importorskip("torch")
    X = _flat_torus(300, 4)
    graph = graph_from_pointcloud(X, n_neighbors=10, algorithm="umap", random_state=4)
    cob, w, d = graph.coboundary_matrix_and_edge_weights()
    n_cover = 6
    pou_np = _random_pou(n_cover, X.shape[0], seed=5)
    dphi = (cob @ pou_np.T).T
    n_edges = w.shape[0]
    manual_unit = float(((dphi / d) ** 2).sum() / (n_edges * n_cover))

    got_unit = _reg_loss(graph, pou_np, "per_edge_unit")
    got_per_edge = _reg_loss(graph, pou_np, "per_edge")
    assert got_unit == pytest.approx(manual_unit, rel=1e-5)
    # UMAP membership weights are not uniform, so dropping them changes the loss
    assert abs(got_unit - got_per_edge) / got_per_edge > 0.05


def test_per_edge_and_unit_coincide_on_unweighted_graph():
    # on an unweighted (knn) graph every w_ij == 1, so per_edge (÷ total_weight)
    # and per_edge_unit (÷ n_edges) are the same loss.
    pytest.importorskip("torch")
    X = _flat_torus(300, 6)
    graph = graph_from_pointcloud(X, n_neighbors=10, algorithm="knn")
    _, w, _ = graph.coboundary_matrix_and_edge_weights()
    assert np.allclose(w, 1.0)  # unweighted
    pou_np = _random_pou(6, X.shape[0], seed=7)
    assert _reg_loss(graph, pou_np, "per_edge") == pytest.approx(
        _reg_loss(graph, pou_np, "per_edge_unit"), rel=1e-6)


def test_per_edge_requires_distances_and_validates_value():
    pytest.importorskip("torch")
    from shapediscover.fuzzy_cover import FuzzyCoverLossFunction

    # a graph built without a point cloud has no per-edge distances
    adjacency = sps.csr_matrix(np.array([[0, 1, 1], [1, 0, 1], [1, 1, 0]], dtype=float))
    graph = WeightedGraph(adjacency)
    with pytest.raises(ValueError, match="per-edge distances"):
        FuzzyCoverLossFunction(graph, regularity_normalization="per_edge")
    with pytest.raises(ValueError, match="regularity_normalization"):
        FuzzyCoverLossFunction(graph, regularity_normalization="bogus")


def test_estimator_none_default_bit_identical():
    pytest.importorskip("torch")
    import synthetic_data as sd  # noqa: E402
    from shapediscover import ShapeDiscover

    X = sd.sphere(300, 2)
    kw = dict(n_cover=12, knn=15, n_max_iter=20, random_state=0,
              verbose=False, plot_loss_curve=False)
    a = ShapeDiscover(**kw).fit_transform(X)
    b = ShapeDiscover(regularity_normalization="none", **kw).fit_transform(X)
    assert np.array_equal(a, b)


def test_estimator_per_edge_runs_and_is_reproducible():
    pytest.importorskip("torch")
    import synthetic_data as sd  # noqa: E402
    from shapediscover import ShapeDiscover

    X = sd.sphere(300, 2)
    kw = dict(n_cover=12, knn=15, n_max_iter=20, random_state=0,
              verbose=False, plot_loss_curve=False,
              regularity_normalization="per_edge")
    a = np.asarray(ShapeDiscover(**kw).fit_transform(X))
    b = np.asarray(ShapeDiscover(**kw).fit_transform(X))
    assert a.shape == (300, 12)
    assert np.isfinite(a).all()
    assert (a >= 0).all() and a.max() <= 1.0 + 1e-6  # valid memberships
    assert np.array_equal(a, b)  # reproducible under a fixed random_state
