"""Freight rate model: predict log(rate per mile), then multiply by distance.

Only numpy/pandas are used so the project runs with the assessment
requirements.  The model is ridge regression on engineered features:
distance, equipment, cleaned weight, market/quote signals, geography,
calendar seasonality, and smoothed pickup/delivery/lane effects.
Unseen cities fall back to the global average effect.
"""
from __future__ import annotations
import numpy as np
import pandas as pd

EQUIPMENT = ["Dry Van", "Flatbed", "Reefer"]


def clean(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    # Negative weight is impossible; treat its magnitude as the recorded
    # weight only when plausible, otherwise mark missing.
    w = df["weight"].astype(float)
    w = np.where(w < 0, np.abs(w), w)
    df["weight_clean"] = np.where((w >= 5000) & (w <= 50000), w, np.nan)
    if "market_index" in df:
        df["market_index"] = df["market_index"].astype(float)
    else:
        df["market_index"] = np.nan
    return df


class FreightModel:
    def __init__(self, alpha: float = 10000.0, smooth: float = 50.0):
        self.alpha = alpha
        self.smooth = smooth

    def _effects(self, train: pd.DataFrame, target: np.ndarray):
        self.global_mean_ = float(np.mean(target))
        self.effects_ = {}
        for col in ["pickup", "delivery"]:
            s = pd.Series(target - self.global_mean_).groupby(train[col].values)
            eff = s.sum() / (s.count() + self.smooth)
            self.effects_[col] = eff.to_dict()
        lane = train["pickup"].astype(str) + "->" + train["delivery"].astype(str)
        s = pd.Series(target - self.global_mean_).groupby(lane.values)
        self.effects_["lane"] = (s.sum() / (s.count() + 200.0)).to_dict()
        self.medians_ = {
            "weight_clean": float(train["weight_clean"].median()),
            "market_index": float(train["market_index"].median()),
        }

    def _features(self, df: pd.DataFrame) -> np.ndarray:
        df = clean(df)
        d = df["distance"].astype(float).clip(lower=1)
        weight = df["weight_clean"].fillna(self.medians_["weight_clean"])
        market = df["market_index"].fillna(self.medians_["market_index"])
        quote = df["quote_signal"].astype(float) if "quote_signal" in df else pd.Series(2.0, index=df.index)
        doy = df["date"].dt.dayofyear.astype(float)
        month = df["date"].dt.month.astype(float)
        # December chart rows have no lat/lon or market/quote columns.
        def col(name, default):
            return df[name].astype(float) if name in df else pd.Series(default, index=df.index, dtype=float)
        plat, plon = col("pickup_lat", 38.0), col("pickup_lon", -84.5)
        dlat, dlon = col("delivery_lat", 41.0), col("delivery_lon", -85.1)
        lane = df["pickup"].astype(str) + "->" + df["delivery"].astype(str)
        feats = [
            np.ones(len(df)),
            np.log(d), 1.0 / np.sqrt(d), d / 1000.0,
            weight / 10000.0, (weight / 10000.0) ** 2,
            market, quote, market * quote,
            np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25),
            np.sin(4 * np.pi * doy / 365.25), np.cos(4 * np.pi * doy / 365.25),
            month / 12.0, doy / 365.25,
            plat / 10.0, plon / 10.0, dlat / 10.0, dlon / 10.0,
            (dlat - plat), (dlon - plon),
            df["pickup"].map(self.effects_["pickup"]).fillna(0).astype(float),
            df["delivery"].map(self.effects_["delivery"]).fillna(0).astype(float),
            lane.map(self.effects_["lane"]).fillna(0).astype(float),
        ]
        for eq in EQUIPMENT:
            feats.append((df["equipment"] == eq).astype(float))
            feats.append(((df["equipment"] == eq).astype(float)) * np.log(d))
        return np.column_stack([np.asarray(f, dtype=float) for f in feats])

    def fit(self, train: pd.DataFrame):
        train = clean(train)
        rpm = train["posted_rate"].astype(float) / train["distance"].astype(float)
        # Winsorise extreme rate-per-mile outliers for training stability.
        lo, hi = rpm.quantile([0.001, 0.999])
        y = np.log(rpm.clip(lo, hi).values)
        self._effects(train, y)
        X = self._features(train)
        self.mu_, self.sd_ = X.mean(0), X.std(0)
        self.sd_[self.sd_ == 0] = 1.0
        self.mu_[0], self.sd_[0] = 0.0, 1.0
        Xs = (X - self.mu_) / self.sd_
        A = Xs.T @ Xs + self.alpha * np.eye(X.shape[1])
        A[0, 0] -= self.alpha
        self.coef_ = np.linalg.solve(A, Xs.T @ y)
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        X = self._features(df)
        Xs = (X - self.mu_) / self.sd_
        rpm = np.exp(Xs @ self.coef_)
        return rpm * df["distance"].astype(float).values


def metrics(y_true, y_pred) -> dict:
    y_true, y_pred = np.asarray(y_true, float), np.asarray(y_pred, float)
    return {
        "mae": float(np.mean(np.abs(y_true - y_pred))),
        "mape_pct": float(np.mean(np.abs(y_true - y_pred) / y_true) * 100),
        "rmse": float(np.sqrt(np.mean((y_true - y_pred) ** 2))),
    }
