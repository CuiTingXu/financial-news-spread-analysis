from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.decomposition import PCA


@dataclass
class PCAOutputs:
    name: str
    model: PCA
    Z_train: np.ndarray
    Z_val: Optional[np.ndarray]
    Z_test: Optional[np.ndarray]
    explained_variance_ratio: np.ndarray


def fit_pca(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    n_components: int = 2,
    random_state: int = 42,
) -> PCAOutputs:
    """PCA fitted on train, then transform val/test."""
    pca = PCA(n_components=n_components, random_state=random_state)
    pca.fit(X_train)
    Z_train = pca.transform(X_train)
    Z_val = pca.transform(X_val) if X_val is not None else None
    Z_test = pca.transform(X_test) if X_test is not None else None
    return PCAOutputs(
        name="PCA",
        model=pca,
        Z_train=Z_train,
        Z_val=Z_val,
        Z_test=Z_test,
        explained_variance_ratio=pca.explained_variance_ratio_,
    )
