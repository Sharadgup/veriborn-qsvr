"""Canonical streaming generators (SEA, Rotating Hyperplane, Agrawal) & poisoning attack wrappers."""

from __future__ import annotations

import numpy as np


def generate_sea_stream(
    n_steps: int = 1000,
    drift_at: int = 500,
    noise: float = 0.05,
    seed: int = 0,
    with_drift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """SEA Concepts (Street & Kim, 2001): d=3 numeric features."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(0.0, 10.0, size=(n_steps, 3))
    y_clean = np.zeros(n_steps, dtype=int)
    for t in range(n_steps):
        if (not with_drift) or t < drift_at:
            y_clean[t] = 1 if (X[t, 0] + X[t, 1] > 8.0) else 0
        else:
            y_clean[t] = 1 if (X[t, 0] + X[t, 1] <= 11.0) else 0
    y_obs = y_clean.copy()
    if noise > 0.0:
        flip = rng.random(n_steps) < noise
        y_obs = np.where(flip, 1 - y_obs, y_obs)
    return X, y_clean, y_obs


def generate_hyperplane_stream(
    n_steps: int = 1000,
    n_features: int = 10,
    n_drift_features: int = 4,
    drift_at: int = 500,
    noise: float = 0.05,
    seed: int = 0,
    with_drift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Rotating Hyperplane (Hulten et al., KDD 2001): d=10 numeric features."""
    rng = np.random.default_rng(seed)
    X = rng.uniform(-1.0, 1.0, size=(n_steps, n_features))
    w = rng.normal(0.0, 1.0, size=n_features)
    w /= np.linalg.norm(w)
    y_clean = np.zeros(n_steps, dtype=int)
    for t in range(n_steps):
        if with_drift and t == drift_at:
            w[:n_drift_features] = -w[:n_drift_features]
        elif with_drift and t > drift_at:
            w[:n_drift_features] += 0.0005
        y_clean[t] = 1 if float(np.dot(X[t], w)) >= 0.0 else 0
    y_obs = y_clean.copy()
    if noise > 0.0:
        flip = rng.random(n_steps) < noise
        y_obs = np.where(flip, 1 - y_obs, y_obs)
    return X, y_clean, y_obs


def generate_agrawal_stream(
    n_steps: int = 1000,
    drift_at: int = 500,
    noise: float = 0.05,
    seed: int = 0,
    with_drift: bool = True,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Agrawal (Agrawal et al., 1993): d=9 features, abrupt function switch."""
    rng = np.random.default_rng(seed)
    salary = rng.uniform(20000, 150000, size=n_steps)
    commission = np.where(salary < 75000, rng.uniform(10000, 75000, size=n_steps), 0.0)
    age = rng.integers(20, 81, size=n_steps).astype(np.float64)
    elevel = rng.integers(0, 5, size=n_steps).astype(np.float64)
    car = rng.integers(1, 21, size=n_steps).astype(np.float64)
    zipcode = rng.integers(0, 9, size=n_steps).astype(np.float64)
    hvalue = (9.0 - zipcode) * 100000.0 * rng.uniform(0.5, 1.5, size=n_steps)
    hyears = rng.integers(1, 31, size=n_steps).astype(np.float64)
    loan = rng.uniform(0.0, 500000.0, size=n_steps)

    X = np.column_stack([salary, commission, age, elevel, car, zipcode, hvalue, hyears, loan])
    y_clean = np.zeros(n_steps, dtype=int)
    for t in range(n_steps):
        if (not with_drift) or t < drift_at:
            y_clean[t] = 1 if (salary[t] + commission[t] - 0.25 * loan[t] > 45000.0) else 0
        else:
            y_clean[t] = 1 if (salary[t] + commission[t] - 0.25 * loan[t] <= 30000.0) else 0
    y_obs = y_clean.copy()
    if noise > 0.0:
        flip = rng.random(n_steps) < noise
        y_obs = np.where(flip, 1 - y_obs, y_obs)
    return X, y_clean, y_obs


def inject_burst_poisoning(
    y_obs: np.ndarray,
    start: int,
    end: int,
    poison_rate: float = 0.90,
    seed: int = 0,
) -> np.ndarray:
    """Burst label-flip poisoning over [start, end)."""
    rng = np.random.default_rng(seed)
    y_poisoned = y_obs.copy()
    mask = rng.random(end - start) < poison_rate
    y_poisoned[start:end] = np.where(mask, 1 - y_poisoned[start:end], y_poisoned[start:end])
    return y_poisoned


def inject_stealth_trigger_poisoning(
    y_obs: np.ndarray,
    stealth_start: int,
    trigger_start: int,
    trigger_end: int,
    stealth_rate: float = 0.12,
    trigger_rate: float = 0.85,
    seed: int = 0,
) -> np.ndarray:
    """Two-stage stealth + trigger poisoning (Seo et al., ICUFN 2026 style)."""
    rng = np.random.default_rng(seed)
    y_poisoned = y_obs.copy()
    m1 = rng.random(trigger_start - stealth_start) < stealth_rate
    y_poisoned[stealth_start:trigger_start] = np.where(
        m1, 1 - y_poisoned[stealth_start:trigger_start], y_poisoned[stealth_start:trigger_start]
    )
    m2 = rng.random(trigger_end - trigger_start) < trigger_rate
    y_poisoned[trigger_start:trigger_end] = np.where(
        m2, 1 - y_poisoned[trigger_start:trigger_end], y_poisoned[trigger_start:trigger_end]
    )
    return y_poisoned
