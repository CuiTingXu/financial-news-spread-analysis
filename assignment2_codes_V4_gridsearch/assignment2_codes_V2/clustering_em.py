from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Dict, Any

import numpy as np
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score


@dataclass
class EMOutputs:
    model: GaussianMixture
    labels_train: np.ndarray
    labels_val: Optional[np.ndarray]
    labels_test: Optional[np.ndarray]
    proba_train: np.ndarray
    proba_val: Optional[np.ndarray]
    proba_test: Optional[np.ndarray]
    metrics_val: Dict[str, Any]


def fit_em_gmm(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    n_components: int,
    random_state: int = 42,
    max_iter: int = 200,
    fit_sample_size: int = 15000,
    silhouette_sample_size: int = 2000,
) -> EMOutputs:
    """Fit Gaussian Mixture (EM) on train only; infer labels/proba on val/test.

    Speed controls (still train-only, no leakage):
    - If train is large, optionally fit on a random subset (fit_sample_size).
    - Silhouette on large val is O(n^2); we compute sampled silhouette.
    """
    rng = np.random.default_rng(random_state)
    X_fit = X_train
    if fit_sample_size is not None and X_train.shape[0] > int(fit_sample_size):
        idx = rng.choice(X_train.shape[0], size=int(fit_sample_size), replace=False)
        X_fit = X_train[idx]

    gmm = GaussianMixture(
        n_components=n_components,
        covariance_type="full",
        max_iter=max_iter,
        random_state=random_state,
    )
    gmm.fit(X_fit)

    labels_train = gmm.predict(X_train)
    proba_train = gmm.predict_proba(X_train)

    labels_val = gmm.predict(X_val) if X_val is not None else None
    proba_val = gmm.predict_proba(X_val) if X_val is not None else None

    labels_test = gmm.predict(X_test) if X_test is not None else None
    proba_test = gmm.predict_proba(X_test) if X_test is not None else None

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
        metrics_val["avg_loglik"] = float(gmm.score(X_val))  # per-sample avg log-likelihood
        metrics_val["bic"] = float(gmm.bic(X_val))
        metrics_val["aic"] = float(gmm.aic(X_val))

    return EMOutputs(
        model=gmm,
        labels_train=labels_train,
        labels_val=labels_val,
        labels_test=labels_test,
        proba_train=proba_train,
        proba_val=proba_val,
        proba_test=proba_test,
        metrics_val=metrics_val,
    )
