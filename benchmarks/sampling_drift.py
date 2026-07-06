"""Size the sampling-invariance problem: how much does the *current* regularity
(Dirichlet) loss drift across the sample size ``n`` and the neighbor count ``k``
on a fixed manifold?

This is the "cheap first step" of the sampling-invariance line (see the project
notes ``sampling-invariance.md`` and the TODO NEXT STAGE item): quantify the drift
of the existing loss *before* implementing Idea A, so we know the size of the
problem and whether the proposed per-edge normalization actually removes it.

Method (the point is to isolate the *discretization* drift, not the cover):

- We evaluate a **fixed continuum** partition of unity, not an optimized cover.
  If we re-optimized at each ``(n, k)`` the cover itself would change and we could
  not attribute the loss change to the normalization. So we build one smooth
  analytic partition of unity on the manifold's angle coordinates (a softmax of
  von Mises bumps on a grid), evaluate it on the sampled points, and feed *that*
  fixed function to the real loss. The only thing that varies across configs is
  the sample and the graph.
- For manifolds with an analytic angle chart (``torus`` R^3 donut,
  ``clifford_torus`` flat T^2) the fixed function is an interpretable von Mises
  PoU on the two recovered angles. For any other manifold (``klein_bottle``,
  ``rp2``, ... -- no global chart) it is a softmax of RBF bumps at fixed ambient
  anchors (k-means centers of one fixed reference sample), the manifold-agnostic
  analog. Both are genuine continuum objects, evaluable at any sample size.
- The graph is built exactly as the default ShapeDiscover pipeline builds it
  (``graph_from_pointcloud(..., algorithm="umap")``), and the loss is the real
  ``FuzzyCoverLossFunction``, so ``reg_current`` is the status-quo loss verbatim.

Three quantities per config:

- ``reg_current``: the current regularity loss (``sum_e w_e (dphi)^2 / sum_e w_e``,
  averaged over cover functions). The status quo. Expected to drift.
- ``reg_peredge``: the per-edge ``div d_ij^2`` form,
  ``sum_e w_e ((dphi)/d_e)^2 / sum_e w_e`` -- the ``|grad phi|^2`` estimator that
  Idea A implements. A preview (computed here from the point coordinates without
  any library change) of whether the fix flattens the drift.
- ``measure``: the measure loss. A control -- it uses no graph, so for a fixed
  continuum function it is invariant to both ``n`` and ``k`` by construction; if
  it drifts, the harness is wrong.

Run: ``python3 -m benchmarks.sampling_drift`` (writes a tidy CSV to
``benchmarks/results/sampling_drift_v0.csv`` and prints drift tables).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import scipy.sparse as sp
import torch

from shapediscover.weighted_graph import graph_from_pointcloud
from shapediscover.fuzzy_cover import FuzzyCoverLossFunction
from . import datasets as ds_mod

RESULTS_DIR = Path(__file__).resolve().parent / "results"

# fixed continuum partition of unity: a g x g grid of von Mises bumps on the two
# torus angles, softmax-normalized. g x g is the number of cover elements (~49,
# in the ballpark of the real n_cover~52 for the 2-torus). kappa sets the bump
# width / overlap. The *character* of the drift is independent of these (it is a
# property of the discretization of any fixed smooth function); they only set the
# absolute magnitude, so any reasonable smooth choice is representative.
GRID = 7
KAPPA = 2.0
# manifolds with an exact analytic angle chart use the interpretable von Mises
# PoU; every other manifold uses the ambient-anchor PoU below (same idea, no
# chart needed), so the instrument is manifold-agnostic (klein_bottle, rp2, ...).
ANGLE_MANIFOLDS = {"torus", "clifford_torus"}
N_COVER = GRID * GRID          # cover elements for the ambient PoU (match the tori)
ANCHOR_REF_N = 3000            # fixed reference sample the anchors are drawn from
ANCHOR_REF_SEED = 0            # ... at a fixed seed, so anchors are the same for all (n, k)


def _recover_angles(name: str, X: np.ndarray, r1: float = 1.0) -> np.ndarray:
    """Analytic inverse from ambient coordinates to the two torus angles.

    ``torus`` (R^3 donut): x=(r1+r2 cos t2) cos t1, y=(...) sin t1, z=r2 sin t2,
    so t1=atan2(y, x) and t2=atan2(z, sqrt(x^2+y^2)-r1) (the r2 factor cancels).
    ``clifford_torus``: coords=[cos a, sin a, cos b, sin b]/sqrt(2), so
    a=atan2(x1, x0), b=atan2(x3, x2).
    """
    if name == "torus":
        t1 = np.arctan2(X[:, 1], X[:, 0])
        rho = np.sqrt(X[:, 0] ** 2 + X[:, 1] ** 2) - r1
        t2 = np.arctan2(X[:, 2], rho)
        return np.stack([t1, t2], axis=1)
    if name == "clifford_torus":
        a = np.arctan2(X[:, 1], X[:, 0])
        b = np.arctan2(X[:, 3], X[:, 2])
        return np.stack([a, b], axis=1)
    raise ValueError(f"no analytic angle inverse for {name!r}")


def _continuum_pou(angles: np.ndarray, grid: int = GRID, kappa: float = KAPPA) -> np.ndarray:
    """Fixed softmax-von-Mises partition of unity, shape (grid**2, n_points).

    ``bump_{ij}(t1, t2) = exp(kappa (cos(t1-mu_i) + cos(t2-nu_j)))`` on a grid of
    centers, softmax-normalized across the grid so every column sums to 1. Smooth
    and analytic, hence a genuine continuum object evaluable at any sample.
    """
    centers = (np.arange(grid) + 0.5) * (2 * np.pi / grid)
    t1 = angles[:, 0][None, :]
    t2 = angles[:, 1][None, :]
    logits = []
    for mu in centers:
        for nu in centers:
            logits.append(kappa * (np.cos(t1[0] - mu) + np.cos(t2[0] - nu)))
    logits = np.stack(logits, axis=0)  # (grid**2, n_points)
    logits = logits - logits.max(axis=0, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=0, keepdims=True)


def _ambient_anchors(name: str, n_cover: int = N_COVER) -> tuple[np.ndarray, float]:
    """Fixed anchor points + RBF bandwidth for the ambient PoU of a manifold.

    The anchors are the k-means centers of a single fixed reference sample
    (``ANCHOR_REF_N`` points at ``ANCHOR_REF_SEED``), so they do not depend on the
    ``(n, k)`` being measured: the continuum function they define is fixed. The
    bandwidth ``gamma`` is set from the median nearest-anchor spacing, so the PoU
    has comparable overlap regardless of the manifold's scale.
    """
    from sklearn.cluster import KMeans
    from sklearn.neighbors import NearestNeighbors

    X_ref = ds_mod.load(name, seed=ANCHOR_REF_SEED, n=ANCHOR_REF_N).X
    centers = KMeans(n_clusters=n_cover, n_init=10, random_state=0).fit(X_ref).cluster_centers_
    nn = NearestNeighbors(n_neighbors=2).fit(centers)
    spacing = float(np.median(nn.kneighbors(centers)[0][:, 1]))  # nearest-anchor dist
    gamma = 1.0 / (2.0 * spacing ** 2)
    return centers, gamma


def _continuum_pou_ambient(X: np.ndarray, anchors: np.ndarray, gamma: float) -> np.ndarray:
    """Fixed softmax-RBF partition of unity in ambient space, (n_cover, n_points).

    ``logit_a(x) = -gamma ||x - anchor_a||^2``, softmax-normalized. A genuine
    continuum object (fixed anchors), so it is the manifold-agnostic analog of the
    von Mises PoU for manifolds without an analytic angle chart.
    """
    d2 = np.sum((X[None, :, :] - anchors[:, None, :]) ** 2, axis=2)  # (n_cover, n)
    logits = -gamma * d2
    logits = logits - logits.max(axis=0, keepdims=True)
    ex = np.exp(logits)
    return ex / ex.sum(axis=0, keepdims=True)


def _edges_upper(adjacency) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Undirected edges (i<j) with weights, matching the loss's coboundary
    convention (it keeps coo entries with ``row < column``)."""
    coo = sp.coo_array(adjacency)
    mask = coo.row < coo.col
    return coo.row[mask], coo.col[mask], coo.data[mask]


def _measure_one(name: str, n: int, k: int, seed: int, anchors=None) -> dict:
    ds = ds_mod.load(name, seed=seed, n=n)  # preprocessing is "none" for all here
    X = ds.X
    if name in ANGLE_MANIFOLDS:
        pou_np = _continuum_pou(_recover_angles(name, X))  # (n_cover, n)
    else:
        centers, gamma = anchors
        pou_np = _continuum_pou_ambient(X, centers, gamma)
    pou = torch.tensor(pou_np, dtype=torch.float32)

    graph = graph_from_pointcloud(X, n_neighbors=k, algorithm="umap", random_state=seed)
    loss_fn = FuzzyCoverLossFunction(graph)
    loss_fn_norm = FuzzyCoverLossFunction(graph, regularity_normalization="per_edge")

    reg_current = float(loss_fn._regularization_loss(pou).detach())
    measure = float(loss_fn._measure_loss(pou).detach())
    # the actual library per-edge-normalized loss (Idea A code path), to confirm
    # it matches the numpy preview below and is flat across n and k.
    reg_lib_norm = float(loss_fn_norm._regularization_loss(pou).detach())

    # per-edge |grad phi|^2 form, computed from the point coordinates (Idea A
    # preview). Same undirected edge set and weights as the loss.
    i, j, w = _edges_upper(graph.adjacency_matrix())
    d = np.linalg.norm(X[i] - X[j], axis=1)
    d = np.maximum(d, 1e-12)
    dphi = pou_np[:, i] - pou_np[:, j]                 # (n_cover, n_edges)
    n_cover = pou_np.shape[0]
    w_sum = float(w.sum())
    reg_peredge = float((w[None, :] * (dphi / d[None, :]) ** 2).sum() / (w_sum * n_cover))
    # cross-check: reconstruct reg_current from the same edges (should match lib)
    reg_current_check = float((w[None, :] * dphi ** 2).sum() / (w_sum * n_cover))

    return {
        "manifold": name, "n": n, "k": k, "seed": seed,
        "reg_current": reg_current, "reg_peredge": reg_peredge,
        "reg_lib_norm": reg_lib_norm,
        "measure": measure, "bandwidth": float(graph.bandwidth()),
        "n_edges": int(len(w)), "reg_current_check": reg_current_check,
    }


def _median_rows(rows: list[dict], keys: list[str]) -> dict:
    out = {k: float(np.median([r[k] for r in rows])) for k in keys}
    return out


def run(manifolds, n_grid, k_grid, n_fixed, k_fixed, seeds, csv_path):
    # cross design: vary n at k=k_fixed, and vary k at n=n_fixed (shared corner)
    configs = sorted({(n, k_fixed) for n in n_grid} | {(n_fixed, k) for k in k_grid})
    all_rows = []
    lines = ["# Sampling drift (current regularity loss vs n and k)\n"]
    metric_keys = ["reg_current", "reg_peredge", "reg_lib_norm", "measure",
                   "bandwidth", "reg_current_check"]

    for name in manifolds:
        anchors = None if name in ANGLE_MANIFOLDS else _ambient_anchors(name)
        per_config = {}
        for (n, k) in configs:
            rows = [_measure_one(name, n, k, s, anchors=anchors) for s in seeds]
            all_rows.extend(rows)
            per_config[(n, k)] = _median_rows(rows, metric_keys)
            # the library per-edge loss must match the independent numpy preview
            rel = abs(per_config[(n,k)]['reg_lib_norm'] - per_config[(n,k)]['reg_peredge'])
            rel /= per_config[(n,k)]['reg_peredge']
            assert rel < 1e-3, f"lib vs preview mismatch at {name} n={n} k={k}: {rel}"
            print(f"[{name}] n={n:6d} k={k:3d}  "
                  f"reg_current={per_config[(n,k)]['reg_current']:.4e}  "
                  f"reg_lib_norm={per_config[(n,k)]['reg_lib_norm']:.4e}  "
                  f"(preview {per_config[(n,k)]['reg_peredge']:.4e})  "
                  f"measure={per_config[(n,k)]['measure']:.4e}")

        # drift tables: normalize each metric to its value at the (n_fixed,k_fixed)
        # corner so the drift (fold-change) is legible.
        base = per_config[(n_fixed, k_fixed)]
        lines.append(f"\n## {name}  (baseline corner n={n_fixed}, k={k_fixed}; "
                     f"values are fold-change vs baseline, median over {len(seeds)} seeds)\n")

        lines.append(f"\n### vary n  (k={k_fixed} fixed)\n")
        lines.append("| n | reg_current | reg_peredge | reg_lib_norm | measure | bandwidth |")
        lines.append("|---|---|---|---|---|---|")
        for n in n_grid:
            c = per_config[(n, k_fixed)]
            lines.append(f"| {n} | {c['reg_current']/base['reg_current']:.3f} | "
                         f"{c['reg_peredge']/base['reg_peredge']:.3f} | "
                         f"{c['reg_lib_norm']/base['reg_lib_norm']:.3f} | "
                         f"{c['measure']/base['measure']:.3f} | "
                         f"{c['bandwidth']/base['bandwidth']:.3f} |")

        lines.append(f"\n### vary k  (n={n_fixed} fixed)\n")
        lines.append("| k | reg_current | reg_peredge | reg_lib_norm | measure | bandwidth |")
        lines.append("|---|---|---|---|---|---|")
        for k in k_grid:
            c = per_config[(n_fixed, k)]
            lines.append(f"| {k} | {c['reg_current']/base['reg_current']:.3f} | "
                         f"{c['reg_peredge']/base['reg_peredge']:.3f} | "
                         f"{c['reg_lib_norm']/base['reg_lib_norm']:.3f} | "
                         f"{c['measure']/base['measure']:.3f} | "
                         f"{c['bandwidth']/base['bandwidth']:.3f} |")

    # write tidy CSV
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    header = ["manifold", "n", "k", "seed", "reg_current", "reg_peredge",
              "reg_lib_norm", "measure", "bandwidth", "n_edges", "reg_current_check"]
    with open(csv_path, "w") as f:
        f.write(",".join(header) + "\n")
        for r in all_rows:
            f.write(",".join(str(r[h]) for h in header) + "\n")

    report = "\n".join(lines)
    print("\n" + report)
    print(f"\n[wrote {csv_path}]")
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--manifolds", nargs="+",
                        default=["torus", "clifford_torus", "klein_bottle", "rp2"])
    parser.add_argument("--n-grid", nargs="+", type=int, default=[1500, 3000, 6000, 12000])
    parser.add_argument("--k-grid", nargs="+", type=int, default=[5, 10, 15, 30])
    parser.add_argument("--n-fixed", type=int, default=3000)
    parser.add_argument("--k-fixed", type=int, default=15)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--csv", type=Path, default=RESULTS_DIR / "sampling_drift_v0.csv")
    args = parser.parse_args(argv)

    run(args.manifolds, args.n_grid, args.k_grid, args.n_fixed, args.k_fixed,
        tuple(range(args.seeds)), args.csv)


if __name__ == "__main__":
    main()
