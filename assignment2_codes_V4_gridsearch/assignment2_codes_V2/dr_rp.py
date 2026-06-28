from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
from sklearn.random_projection import GaussianRandomProjection


@dataclass
class DROutputs:
    name: str
    model: object
    Z_train: np.ndarray
    Z_val: Optional[np.ndarray]
    Z_test: Optional[np.ndarray]


def fit_rp(
    X_train: np.ndarray,
    X_val: Optional[np.ndarray],
    X_test: Optional[np.ndarray],
    n_components: int = 2,
    random_state: int = 42,
) -> DROutputs:
    """Randomized Projections fitted on train, then transform val/test."""
    rp = GaussianRandomProjection(n_components=n_components, random_state=random_state)
    rp.fit(X_train)
    Z_train = rp.transform(X_train)
    Z_val = rp.transform(X_val) if X_val is not None else None
    Z_test = rp.transform(X_test) if X_test is not None else None
    return DROutputs(name="RP", model=rp, Z_train=Z_train, Z_val=Z_val, Z_test=Z_test)
