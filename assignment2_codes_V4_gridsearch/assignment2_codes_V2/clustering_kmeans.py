from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


@dataclass
class KMeansOutputs:
    model: KMeans
    labels_train: np.ndarray
    labels_val: Optional[np.ndarray]
    labels_test: Optional[np.ndarray]
    metrics_val: Dict[str, Any]


def fit_kmeans(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    n_clusters: int,
    random_state: int = 42,
    max_iter: int = 200,
    fit_sample_size: int = 15000,
    silhouette_sample_size: int = 2000,
) -> KMeansOutputs:
    """Fit KMeans on train only; infer labels on val/test.

    Speed controls (still train-only, no leakage):
    - If train is large, optionally fit on a random subset (fit_sample_size).
    - Silhouette on large val is O(n^2); we compute sampled silhouette.
    """
    rng = np.random.default_rng(random_state)
    X_fit = X_train
    if fit_sample_size is not None and X_train.shape[0] > int(fit_sample_size):
        idx = rng.choice(X_train.shape[0], size=int(fit_sample_size), replace=False)
        X_fit = X_train[idx]

    km = KMeans(
        n_clusters=n_clusters,
        n_init=10,
        max_iter=max_iter,
        algorithm="elkan",
        random_state=random_state,
    )
    km.fit(X_fit)

    labels_train = km.predict(X_train)  # label full train set
    labels_val = km.predict(X_val) if X_val is not None else None
    labels_test = km.predict(X_test) if X_test is not None else None

    metrics_val: Dict[str, Any] = {}
    if X_val is not None and labels_val is not None:
        if len(np.unique(labels_val)) > 1:
            ss = min(int(silhouette_sample_size), X_val.shape[0])
            metrics_val["silhouette"] = float(
                silhouette_score(X_val, labels_val, sample_size=ss, random_state=random_state)
            )
        else:
            metrics_val["silhouette"] = float("nan")
        metrics_val["davies_bouldin"] = float(davies_bouldin_score(X_val, labels_val))
        metrics_val["calinski_harabasz"] = float(calinski_harabasz_score(X_val, labels_val))

    return KMeansOutputs(
        model=km,
        labels_train=labels_train,
        labels_val=labels_val,
        labels_test=labels_test,
        metrics_val=metrics_val,
    )
