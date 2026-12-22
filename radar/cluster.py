"""DBSCAN over filtered, road-masked grid cells.

What is being clustered is **cells**, not raw returns. That is the point of the
grid: by the time DBSCAN runs, each input has been seen across frames, quantised
to the lattice, confidence-screened and road-masked, so it is far better
conditioned than a single sparse sweep.

Clustering is deliberately motion-blind. An earlier version clustered moving and
stationary cells as two separate populations, on the reasoning that a car
passing a row of parked cars would otherwise merge with them and average to a
standstill. Measured on mini_val before commit c8afa1d, that split earned
nothing: precision 56.6% vs
57.0% and the static/dynamic call 94.7% vs 94.0%, i.e. slightly *worse* on
recall than leaving it out. It was removed. Velocity is carried on each cell and
attached to each object; it does not need to steer the clustering as well.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.cluster import DBSCAN


@dataclass
class ClusterConfig:
    eps: float = 2.0          # metres; two cells at 1 m resolution
    # min_samples=1 lets a single confident cell stand alone as a detection.
    # Unusual, and measured on mini_train (radar-visible GT, 4 m): with 2,
    # DBSCAN discards isolated confident cells as noise, recall falls from
    # 63.1% to 38.3% and precision rises from 42.6% to 63.8%. F1 and AP both
    # favour 1 (docs/stage1_radar_grid.md §5).
    # Radar is sparse enough that a cell which already cleared the log-odds and
    # hit-count bars is real evidence; noise rejection belongs in that filter.
    min_samples: int = 1
    # Off by default. DBSCAN counts a point as core when the *sum of weights* in
    # its neighbourhood reaches min_samples. p_exist is clamped at 0.982, so a
    # lone cell never reaches 1 and is always labelled noise: with weights on,
    # min_samples=1 silently meant "at least two cells". Confidence screening
    # already happens in the grid filter, so it is not repeated here.
    weight_by_confidence: bool = False


def cluster_cells(snapshot, config: ClusterConfig | None = None) -> np.ndarray:
    """(M,) cluster label per cell, -1 for noise.

    Confidence is fed in as DBSCAN's sample weight, so a cell we are sure about
    can anchor a cluster while one that barely cleared threshold needs company.
    """
    config = config or ClusterConfig()
    if snapshot.is_empty:
        return np.zeros(0, dtype=int)
    if len(snapshot) < config.min_samples:
        return np.full(len(snapshot), -1, dtype=int)

    weights = snapshot.p_exist if config.weight_by_confidence else None
    return DBSCAN(eps=config.eps,
                  min_samples=config.min_samples).fit_predict(
                      snapshot.centers_global, sample_weight=weights).astype(int)
