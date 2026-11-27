"""
ML strategy — XGBoost classifier predicting next-move direction.
Layer: strategy. No DB/Redis/order imports.

Model is trained offline by training/train_ml.py and saved to config ml.model_path.
Live: build ML features from the latest bars, predict class probabilities,
emit 'long'/'short' only when the winning class probability ≥ proba_threshold.

Classes: 0 = down (short), 1 = flat (no trade), 2 = up (long)
(XGBoost needs 0-indexed labels; train_ml maps -1/0/1 → 0/1/2.)
"""

import logging
import os

import numpy as np
import pandas as pd

from data.features import ML_FEATURE_COLS, build_ml_features
from strategy.base import FLAT, LONG, SHORT, Strategy

logger = logging.getLogger(__name__)


class MLStrategy(Strategy):

    def __init__(self) -> None:
        self._model = None
        self._model_path: str | None = None

    def _load_model(self, model_path: str):
        """Lazy-load model once; reload if path changed (hot-swap retrained model)."""
        if self._model is not None and self._model_path == model_path:
            return self._model
        if not os.path.exists(model_path):
            logger.error("ML model not found — run training/train_ml.py first",
                         extra={"model_path": model_path})
            return None
        import xgboost as xgb
        booster = xgb.XGBClassifier()
        booster.load_model(model_path)
        self._model = booster
        self._model_path = model_path
        logger.info("ML model loaded", extra={"model_path": model_path})
        return booster

    def signals(self, df: pd.DataFrame, config: dict) -> pd.Series:
        """
        Predict every bar at once. Bars without enough ML warmup history (or with
        no model available) get 0. Requires an `open_time` column for alignment.
        """
        flat = pd.Series(FLAT, index=df.index, dtype="int8")
        ml_cfg = config.get("ml", {})
        model_path = ml_cfg.get("model_path", "training/models/xgb_signal.json")
        threshold = float(ml_cfg.get("proba_threshold", 0.55))

        model = self._load_model(model_path)
        if model is None or df.empty:
            return flat

        feat = build_ml_features(df)
        if feat.empty:
            return flat

        try:
            proba = model.predict_proba(feat[ML_FEATURE_COLS])  # [p_down, p_flat, p_up]
        except Exception as exc:
            logger.error("ML predict failed", exc_info=exc)
            return flat

        cls = proba.argmax(axis=1)
        conf = proba.max(axis=1)
        # class 1 = flat → no trade; below threshold → no trade
        sig = np.where(conf < threshold, FLAT, np.where(cls == 2, LONG, np.where(cls == 0, SHORT, FLAT)))
        by_time = pd.Series(sig, index=pd.DatetimeIndex(feat["open_time"]))
        aligned = by_time.reindex(pd.DatetimeIndex(df["open_time"])).fillna(FLAT).to_numpy()
        return pd.Series(aligned, index=df.index, dtype="int8")
