"""
End-to-end Sand Production Prediction Pipeline.

Integrates Layer 1 (onset), Layer 2 (rate), and Layer 3 (recommendation)
into a single predict() interface. Also computes MSFR via binary search.

All pressures are in bar; sand rates are in g/s.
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
            Required keys: qg_mmscfd, bhfp_bar, pi_bar, water_cut_frac,
                           cumulative_prod_bscf, choke_size_64ths,
                           ucs_bar, porosity, permeability_md, clay_content,
                           vsh, friction_angle_deg, cohesion_bar, biot_coeff,
                           grain_size_d50_mm, cdp_bar

        Returns
        -------
        dict with keys: onset_probability, predicted_sand_rate_g_s,
                        msfr_mmscfd, recommendation (dict)
        """
        df = self._to_frame(inputs)
        df = engineer_features(df)

        onset_prob = float(self.onset_model.predict_proba(df)[0])
        # Cascade gate: Layer 2 was trained on sand-active cases only, so
        # multiply by onset_prob to correctly approach zero in safe conditions.
        sand_rate = float(self.rate_model.predict(df)[0]) * onset_prob

        msfr = self._compute_msfr(inputs)

        rec = get_recommendation(
            sand_rate_g_s=sand_rate,
            onset_probability=onset_prob,
            current_qg_mmscfd=inputs['qg_mmscfd'],
            msfr_mmscfd=msfr,
            clay_content=inputs.get('clay_content', 0.0),
            cumulative_prod_bscf=inputs.get('cumulative_prod_bscf', 0.0),
            d50_mm=inputs.get('grain_size_d50_mm', 0.25),
            permeability_md=inputs.get('permeability_md', 100.0),
        )

        return {
            "onset_probability": round(onset_prob, 4),
            "predicted_sand_rate_g_s": round(sand_rate, 4),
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
                      rate_threshold_gs: float = 0.001,
                      qg_low: float = 0.1, qg_high: float = 60.0,
                      n_iter: int = 20) -> float:
        """
        Binary search for the maximum Qg where onset_prob < threshold
        AND sand_rate < rate_threshold_gs (g/s). Returns MSFR in MMscfd.

        Uses gas-well deliverability (quadratic): Pi² - Pwf² = C × Qg,
        calibrated to the current operating point.
        """
        pi = float(base_inputs['pi_bar'])
        bhfp0 = float(base_inputs['bhfp_bar'])
        qg0 = max(float(base_inputs['qg_mmscfd']), 0.1)
        pi2 = pi ** 2
        # Deliverability coefficient bar²/MMscfd
        C = max((pi2 - bhfp0 ** 2) / qg0, 0.01)

        def _bhfp_at(qg):
            return float(np.sqrt(max(pi2 - C * qg, 49.0)))  # 7² = 49 (min BHFP = 7 bar)

        def exceeds_threshold(qg):
            inp = {**base_inputs, 'qg_mmscfd': qg}
            inp['bhfp_bar'] = _bhfp_at(qg)
            df = engineer_features(self._to_frame(inp))
            prob = float(self.onset_model.predict_proba(df)[0])
            # Cascade gate: effective rate = raw_rate × onset_prob
            rate = float(self.rate_model.predict(df)[0]) * prob
            return prob >= onset_threshold or rate >= rate_threshold_gs

        if exceeds_threshold(qg_low):
            return qg_low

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

        Uses the gas-well deliverability equation (Darcy-Forchheimer simplified):
            Pi² - Pwf² = C × Qg
        calibrated to the current operating point so BHFP scales physically
        rather than linearly, producing realistic drawdown variation across
        the full flow-rate range.
        """
        if qg_range is None:
            qg_range = np.linspace(0.5, 60.0, 60)

        pi = float(base_inputs['pi_bar'])
        bhfp0 = float(base_inputs['bhfp_bar'])
        qg0 = max(float(base_inputs['qg_mmscfd']), 0.1)

        pi2 = pi ** 2
        # Deliverability coefficient (bar²/MMscfd) — calibrated at current point
        C = max((pi2 - bhfp0 ** 2) / qg0, 0.01)

        rows = []
        for qg in qg_range:
            inp = {**base_inputs, 'qg_mmscfd': qg}
            # Quadratic deliverability: Pwf = sqrt(Pi² - C·Qg), floor at 7 bar
            inp['bhfp_bar'] = float(np.sqrt(max(pi2 - C * qg, 49.0)))
            df = engineer_features(self._to_frame(inp))
            prob = float(self.onset_model.predict_proba(df)[0])
            rate = float(self.rate_model.predict(df)[0]) * prob  # cascade gate
            rows.append({'qg_mmscfd': qg, 'onset_prob': prob, 'sand_rate_g_s': rate})

        return pd.DataFrame(rows)

    # ------------------------------------------------------------------
    # Time-horizon forecast
    # ------------------------------------------------------------------

    def predict_horizon(self, inputs: dict, horizon_days: int = 30,
                        time_step_days: int = 1) -> pd.DataFrame:
        """
        Forecast sand production over `horizon_days` using material-balance depletion.

        Parameters
        ----------
        inputs         : dict — current well operating point (same keys as predict())
        horizon_days   : total forecast period in days
        time_step_days : simulation granularity in days (default 1)

        Returns
        -------
        pd.DataFrame with columns:
            day, qg_mmscfd, pi_bar, bhfp_bar, drawdown_bar,
            onset_probability, sand_rate_g_s, cumulative_sand_kg, risk_level
        """
        state = {**inputs}
        ogip = float(inputs.get('ogip_bscf', 500.0))
        initial_pi = float(inputs['pi_bar'])
        pi_floor = initial_pi * 0.15
        base_wc = float(inputs.get('water_cut_frac', 0.01))

        # Fixed-BHFP depletion model: wellhead pressure (and thus BHFP) is held
        # approximately constant by the choke, so rate declines as Pi falls.
        # Gas deliverability: Qg = C × (Pi² - BHFP_fixed²)
        # C is calibrated to the initial operating point.
        bhfp_fixed = float(inputs['bhfp_bar'])
        qg0 = max(float(inputs['qg_mmscfd']), 0.1)
        pi2_0 = initial_pi ** 2
        bhfp2_fixed = bhfp_fixed ** 2
        C_deliv = qg0 / max(pi2_0 - bhfp2_fixed, 0.01)  # MMscfd / bar²

        # Physics-based temporal scaling anchors.
        # The ML model has low resolution in the small-excess region, so we apply
        # the underlying drag-force physics to track how sand rate evolves with
        # changing drawdown and flow rate:
        #   sand_rate ∝ excess_drawdown^1.2 × Qg^0.7
        cdp = float(inputs.get('cdp_bar', 10.0))
        initial_excess = max((initial_pi - bhfp_fixed) - cdp, 0.0)
        sand_rate_day0 = None     # ML baseline at day 0 (set on first iteration)

        rows = []
        cum_sand_kg = 0.0

        day = 0
        while True:
            df = self._to_frame(state)
            df = engineer_features(df)
            onset_prob = float(self.onset_model.predict_proba(df)[0])
            # Cascade gate: ML rate × onset probability
            sand_rate_ml = float(self.rate_model.predict(df)[0]) * onset_prob

            if day == 0:
                # Day 0 — use ML prediction directly as the baseline
                sand_rate_day0 = sand_rate_ml
                sand_rate = sand_rate_ml
            else:
                # Subsequent days — apply physics-based temporal scaling so
                # the forecast reflects actual changes in drawdown and flow rate
                # rather than a flat line multiplied by the number of days.
                current_excess = max((state['pi_bar'] - state['bhfp_bar']) - cdp, 0.0)
                if initial_excess > 1e-3 and sand_rate_day0 > 1e-6:
                    excess_scale = (current_excess / initial_excess) ** 1.2
                    qg_scale     = (state['qg_mmscfd'] / qg0) ** 0.7
                    sand_rate = sand_rate_day0 * excess_scale * qg_scale
                else:
                    # No initial excess (safe condition) — just use ML directly
                    sand_rate = sand_rate_ml

            if day > 0:
                # g/s → kg/day: × 86.4 | then × time_step_days = kg this step
                cum_sand_kg += sand_rate * 86.4 * time_step_days

            if sand_rate < 0.002 and onset_prob < 0.3:
                risk = 'LOW'
            elif sand_rate < 0.02 or onset_prob < 0.5:
                risk = 'MODERATE'
            elif sand_rate < 0.1 or onset_prob < 0.75:
                risk = 'HIGH'
            elif sand_rate < 0.4:
                risk = 'SEVERE'
            else:
                risk = 'CRITICAL'

            rows.append({
                'day': day,
                'qg_mmscfd': round(state['qg_mmscfd'], 3),
                'pi_bar': round(state['pi_bar'], 2),
                'bhfp_bar': round(state['bhfp_bar'], 2),
                'drawdown_bar': round(state['pi_bar'] - state['bhfp_bar'], 2),
                'onset_probability': round(onset_prob, 4),
                'sand_rate_g_s': round(sand_rate, 5),
                'cumulative_sand_kg': round(cum_sand_kg, 3),
                'risk_level': risk,
            })

            if day >= horizon_days:
                break

            # -- Material-balance depletion step --
            # Use current qg for this step's production
            daily_bscf = state['qg_mmscfd'] * time_step_days / 1000.0
            state['cumulative_prod_bscf'] = state.get('cumulative_prod_bscf', 0.0) + daily_bscf
            dp = initial_pi * daily_bscf / max(ogip, 1.0)
            new_pi = max(state['pi_bar'] - dp, pi_floor)
            state['pi_bar'] = new_pi

            # Fixed-BHFP: rate declines as Pi² - BHFP_fixed² shrinks
            new_pi2 = new_pi ** 2
            new_qg = max(C_deliv * max(new_pi2 - bhfp2_fixed, 0.0), 0.1)
            state['qg_mmscfd'] = new_qg
            state['bhfp_bar'] = bhfp_fixed  # BHFP held constant by choke

            depletion_progress = (initial_pi - new_pi) / max(initial_pi - pi_floor, 0.1)
            state['water_cut_frac'] = min(base_wc + 0.25 * depletion_progress, 0.50)

            day += time_step_days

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
            'perf_diam_in': 0.5,
            'ogip_bscf': 500.0,
            'completion_type': 0,
            'acoustic_sand_ppm': 0.0,
        }
        row = {**defaults, **inputs}
        return pd.DataFrame([row])
