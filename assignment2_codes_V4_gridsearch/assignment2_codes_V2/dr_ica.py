from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.decomposition import FastICA


@dataclass
class DROutputs:
    name: str
    model: object
    Z_train: np.ndarray
    Z_val: Optional[np.ndarray]
    Z_test: Optional[np.ndarray]


def fit_ica(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    n_components: int = 2,
    random_state: int = 42,
    max_iter: int = 1000,
) -> DROutputs:
    """ICA fitted on train, then transform val/test."""
    ica = FastICA(
        n_components=n_components,
        random_state=random_state,
        max_iter=max_iter,
        whiten="unit-variance",
    )
    ica.fit(X_train)
    Z_train = ica.transform(X_train)
    Z_val = ica.transform(X_val) if X_val is not None else None
    Z_test = ica.transform(X_test) if X_test is not None else None
    return DROutputs(name="ICA", model=ica, Z_train=Z_train, Z_val=Z_val, Z_test=Z_test)
