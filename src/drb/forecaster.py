"""Global quantile forecaster trained on the training VM group only.

Target: (1-alpha)-quantile of utilisation over the next planning horizon (fraction of original allocation).
The model regresses the median of that target (risk is handled by the margin, not by the model).
"""
from __future__ import annotations

import numpy as np

from .features import compute_features, future_label


def make_model(kind: str, params: dict, seed: int):
    if kind == "lightgbm":
        import lightgbm as lgb
        return lgb.LGBMRegressor(objective="quantile", alpha=0.5, random_state=seed, **params)
    if kind == "xgboost":
        import xgboost as xgb
        return xgb.XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5, random_state=seed, **params)
    raise ValueError(kind)


def training_origins(retrain_t: int, horizon_steps: int, stride_steps: int, history_min_steps: int) -> list[int]:
    """Origins whose label window [o, o+H) ends at or before retrain_t, spaced by stride (latest first)."""
    last = retrain_t - horizon_steps
    out = []
    o = last
    while o >= history_min_steps:
        out.append(o)
        o -= stride_steps
    return sorted(out)


def build_training_set(u: np.ndarray, log_vcpu: np.ndarray, log_mem: np.ndarray, retrain_t: int,
                       horizon_steps: int, stride_steps: int, history_min_steps: int, steps_per_day: int,
                       alpha: float) -> tuple[np.ndarray, np.ndarray]:
    Xs, ys = [], []
    for o in training_origins(retrain_t, horizon_steps, stride_steps, history_min_steps):
        assert o + horizon_steps <= retrain_t, "label window must end before the retrain time"
        X = compute_features(u, o, steps_per_day, alpha, horizon_steps, log_vcpu, log_mem)
        y = future_label(u, o, horizon_steps, alpha)
        keep = ~np.isnan(y)
        Xs.append(X[keep])
        ys.append(y[keep])
    if not Xs:
        return np.empty((0, 0), np.float32), np.empty(0)
    return np.vstack(Xs), np.concatenate(ys)


def fit_models(u_train: np.ndarray, log_vcpu: np.ndarray, log_mem: np.ndarray, retrain_times: list[int],
               horizon_steps: int, stride_steps: int, history_min_steps: int, steps_per_day: int, alpha: float,
               kind: str, params: dict, seed: int) -> list[tuple[int, object, int]]:
    """One model per retrain time; returns [(retrain_t, model, n_rows)]."""
    out = []
    for rt in retrain_times:
        X, y = build_training_set(u_train, log_vcpu, log_mem, rt, horizon_steps, stride_steps,
                                  history_min_steps, steps_per_day, alpha)
        if len(y) < 50:
            raise RuntimeError(f"too few training rows ({len(y)}) for retrain time {rt}")
        m = make_model(kind, params, seed)
        m.fit(X, y)
        out.append((rt, m, len(y)))
    return out


def model_for_time(models: list[tuple[int, object, int]], t: int):
    best = None
    for rt, m, _ in models:
        if rt <= t:
            best = m
    if best is None:
        raise ValueError(f"no model trained at or before t={t}")
    return best
