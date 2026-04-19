"""
End-to-end Sand Production Prediction Pipeline.

Integrates Layer 1 (onset), Layer 2 (rate), and Layer 3 (recommendation)
into a single predict() interface. Also computes MSFR via binary search.
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional

from .features import engineer_features
from .models import SandOnsetClassifier, SandRateRegressor
from .recommender import Recommendation, get_recommendation

MODELS_DIR = Path(__file__).parent.parent / "models"


class SandProductionPipeline:
    """
    Full three-layer sand production prediction pipeline.

    Usage:
        pipeline = SandProductionPipeline.load()
        result = pipeline.predict(input_dict)
    """

    def __init__(self, onset_model: SandOnsetClassifier, rate_model: SandRateRegressor):
        self.onset_model = onset_model
        self.rate_model = rate_model

    # ------------------------------------------------------------------
    # Core prediction
    # ------------------------------------------------------------------

    def predict(self, inputs: dict) -> dict:
        """
        Run full pipeline on a single well operating point.

        Parameters
        ----------
        inputs : dict  — all production and formation parameters
            Required keys: qg_mmscfd, bhfp_psi, pi_psi, water_cut_frac,
                           cumulative_prod_bscf, choke_size_64ths,
                           ucs_psi, porosity, permeability_md, clay_content,
                           vsh, friction_angle_deg, cohesion_psi, biot_coeff,
                           grain_size_d50_mm, cdp_psi

        Returns
        -------
        dict with keys: onset_prob, predicted_sand_rate_kg_day,
                        msfr_mmscfd, recommendation (dict)
        """
        df = self._to_frame(inputs)
        df = engineer_features(df)

        onset_prob = float(self.onset_model.predict_proba(df)[0])
        sand_rate = float(self.rate_model.predict(df)[0])

        msfr = self._compute_msfr(inputs)

        rec = get_recommendation(
            sand_rate_kg_day=sand_rate,
            onset_probability=onset_prob,
            current_qg_mmscfd=inputs['qg_mmscfd'],
            msfr_mmscfd=msfr,
            clay_content=inputs.get('clay_content', 0.0),
            cumulative_prod_bscf=inputs.get('cumulative_prod_bscf', 0.0),
        )

        return {
            "onset_probability": round(onset_prob, 4),
            "predicted_sand_rate_kg_day": round(sand_rate, 3),
            "predicted_sand_rate_pptb": round(sand_rate * 0.622, 3),
            "msfr_mmscfd": round(msfr, 2),
            "recommendation": rec.to_dict(),
            "risk_level": rec.risk_level,
            "risk_color": rec.risk_color,
            "alert": rec.alert_message,
        }

    # ------------------------------------------------------------------
    # MSFR computation (Maximum Sand-Free Rate)
    # ------------------------------------------------------------------

    def _compute_msfr(self, base_inputs: dict,
                      onset_threshold: float = 0.25,
                      rate_threshold_kg: float = 0.08,
                      qg_low: float = 0.1, qg_high: float = 20.0,
                      n_iter: int = 20) -> float:
        """
        Binary search for the maximum Qg where onset_prob < threshold
        AND sand_rate < rate_threshold. Returns MSFR in MMscfd.
        """
        def exceeds_threshold(qg):
            inp = {**base_inputs, 'qg_mmscfd': qg}
            # Approximate BHFP change with Qg (simple Darcy relation)
            dp_per_mmscfd = (base_inputs['pi_psi'] - base_inputs['bhfp_psi']) / max(base_inputs['qg_mmscfd'], 0.1)
            inp['bhfp_psi'] = max(base_inputs['pi_psi'] - dp_per_mmscfd * qg, 100.0)
            df = engineer_features(self._to_frame(inp))
            prob = float(self.onset_model.predict_proba(df)[0])
            rate = float(self.rate_model.predict(df)[0])
            return prob >= onset_threshold or rate >= rate_threshold_kg

        # If even the lowest rate is risky, return minimum
        if exceeds_threshold(qg_low):
            return qg_low

        # If current rate is safe, search upward from current
        lo, hi = qg_low, qg_high
        for _ in range(n_iter):
            mid = (lo + hi) / 2.0
            if exceeds_threshold(mid):
                hi = mid
            else:
                lo = mid
        return lo

    # ------------------------------------------------------------------
    # Rate sweep (sand rate vs Qg curve)
    # ------------------------------------------------------------------

    def rate_vs_flow_curve(self, base_inputs: dict,
                           qg_range: np.ndarray = None) -> pd.DataFrame:
        """
        Sweep Qg from low to high and return onset_prob and sand_rate at each point.
        Useful for plotting the operating envelope.
        """
        if qg_range is None:
            qg_range = np.linspace(0.5, 15.0, 50)

        rows = []
        dp_per_mmscfd = (base_inputs['pi_psi'] - base_inputs['bhfp_psi']) / max(base_inputs['qg_mmscfd'], 0.1)

        for qg in qg_range:
            inp = {**base_inputs, 'qg_mmscfd': qg}
            inp['bhfp_psi'] = max(base_inputs['pi_psi'] - dp_per_mmscfd * qg, 100.0)
            df = engineer_features(self._to_frame(inp))
            prob = float(self.onset_model.predict_proba(df)[0])
            rate = float(self.rate_model.predict(df)[0])
            rows.append({'qg_mmscfd': qg, 'onset_prob': prob, 'sand_rate_kg_day': rate})

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self):
        self.onset_model.save()
        self.rate_model.save()

    @classmethod
    def load(cls):
        onset = SandOnsetClassifier.load()
        rate = SandRateRegressor.load()
        return cls(onset, rate)

    @classmethod
    def models_exist(cls) -> bool:
        return (MODELS_DIR / "layer1_onset.joblib").exists() and \
               (MODELS_DIR / "layer2_rate.joblib").exists()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _to_frame(inputs: dict) -> pd.DataFrame:
        defaults = {
            'temp_r': 620.0,
            'z_factor': 0.85,
            'n_perfs': 4,
            'ogip_bscf': 500.0,
        }
        row = {**defaults, **inputs}
        return pd.DataFrame([row])
