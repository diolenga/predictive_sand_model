"""
Synthetic data generator for the sand production predictive model.

Generates physics-consistent training data by:
  1. Sampling realistic formation/geomechanical properties per well
  2. Simulating monthly production time-steps with depletion
  3. Labelling sand onset via CDP (Critical Drawdown Pressure)
  4. Computing sand rate using a drag-force physics model with noise

Run: python data/generate_data.py
Outputs: data/synthetic_timeseries.csv

All output pressures are in BAR; sand rate is in g/s.
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))
from src.geomechanics import compute_cdp, sanding_onset_physics
from src.features import COMPLETION_FACTORS

np.random.seed(42)
rng = np.random.default_rng(42)

N_WELLS = 200
TIME_STEPS = 60          # monthly time steps per well

BAR_TO_PSI = 14.5038     # 1 bar = 14.5038 psi (used for internal physics)
PSI_TO_BAR = 1.0 / BAR_TO_PSI

# Completion type distribution for a typical offshore gas field
_COMPLETION_PROBS = [0.35, 0.20, 0.20, 0.18, 0.07]  # open hole → frac pack


# ---------------------------------------------------------------------------
# Static well properties
# ---------------------------------------------------------------------------

def _generate_well_static() -> pd.DataFrame:
    depth = rng.uniform(6000, 14000, N_WELLS)   # ft (internal only)

    # Geomechanics (generate in psi, convert to bar at output)
    ucs_psi = rng.uniform(1000, 9000, N_WELLS)
    young_mod = rng.uniform(5e5, 5e6, N_WELLS)   # psi (internal)
    poisson = rng.uniform(0.15, 0.35, N_WELLS)
    fric_angle = rng.uniform(22, 40, N_WELLS)    # degrees
    cohesion_psi = ucs_psi * rng.uniform(0.06, 0.14, N_WELLS)
    biot = rng.uniform(0.60, 0.95, N_WELLS)

    # Petrophysics (unitless or mm — unchanged)
    porosity = rng.uniform(0.10, 0.32, N_WELLS)
    perm = 10 ** rng.uniform(0.0, 3.0, N_WELLS)  # mD (log-uniform 1–1000)
    d50 = rng.uniform(0.05, 0.50, N_WELLS)        # mm grain size
    clay = rng.uniform(0.02, 0.28, N_WELLS)
    vsh = rng.uniform(0.05, 0.40, N_WELLS)

    # In-situ stresses (psi, internal)
    obg = rng.uniform(0.88, 1.05, N_WELLS)
    sigma_v_psi = obg * depth
    k0 = rng.uniform(0.50, 0.88, N_WELLS)
    sigma_H_psi = k0 * sigma_v_psi * rng.uniform(1.0, 1.25, N_WELLS)
    sigma_h_psi = k0 * sigma_v_psi * rng.uniform(0.75, 1.0, N_WELLS)

    # Pore pressure (psi, internal)
    ppg = rng.uniform(0.43, 0.54, N_WELLS)
    pi_psi = ppg * depth

    # Convert pressures to bar for CDP computation and output
    ucs_bar = ucs_psi * PSI_TO_BAR
    cohesion_bar = cohesion_psi * PSI_TO_BAR
    sigma_h_bar = sigma_h_psi * PSI_TO_BAR
    sigma_H_bar = sigma_H_psi * PSI_TO_BAR
    pi_bar = pi_psi * PSI_TO_BAR

    # OGIP estimate (Bscf) — roughly correlated with perm and area
    ogip = rng.uniform(100, 800, N_WELLS)

    # Completion type (static per well)
    completion_type = rng.choice(5, size=N_WELLS, p=_COMPLETION_PROBS)
    completion_factor = np.array([COMPLETION_FACTORS[c] for c in completion_type])

    # Perforation geometry (static per well)
    n_perfs = rng.integers(2, 7, N_WELLS).astype(float)   # 2–6 shots per foot
    perf_diam_in = rng.uniform(0.35, 0.65, N_WELLS)        # inches

    # CDP computed in bar
    cdp_bar = np.array([
        compute_cdp(ucs_bar[i], fric_angle[i], biot[i], poisson[i],
                    sigma_h_bar[i], sigma_H_bar[i], pi_bar[i])
        for i in range(N_WELLS)
    ])

    return pd.DataFrame({
        'well_id': [f'WELL-{i+1:03d}' for i in range(N_WELLS)],
        'depth_ft': depth,
        # Geomechanics in bar
        'ucs_bar': ucs_bar,
        'poisson_ratio': poisson,
        'friction_angle_deg': fric_angle,
        'cohesion_bar': cohesion_bar,
        'biot_coeff': biot,
        # Petrophysics
        'porosity': porosity,
        'permeability_md': perm,
        'grain_size_d50_mm': d50,
        'clay_content': clay,
        'vsh': vsh,
        # Reservoir pressures in bar
        'pi_bar': pi_bar,
        'cdp_bar': cdp_bar,
        # Other
        'ogip_bscf': ogip,
        'temp_r': 560 + depth * 0.012,
        'completion_type': completion_type,
        'completion_factor': completion_factor,
        'n_perfs': n_perfs,
        'perf_diam_in': perf_diam_in,
        # Keep psi versions for internal physics (not output as features)
        '_pi_psi': pi_psi,
        '_cdp_psi': cdp_bar * BAR_TO_PSI,
        '_cohesion_psi': cohesion_psi,
    })


# ---------------------------------------------------------------------------
# Physics sand rate (internal — operates in psi for calibrated coefficients)
# ---------------------------------------------------------------------------

def _physics_sand_rate_psi(drawdown_psi, cdp_psi, qg, porosity, permeability,
                            clay_content, biot, cohesion_psi, fric_angle):
    """Physics-informed sand rate (kg/day) given operating conditions (psi units internally)."""
    excess = max(0.0, drawdown_psi - cdp_psi)
    if excess < 1e-3:
        return rng.exponential(0.002)   # background noise only (kg/day)

    phi_rad = np.radians(fric_angle)
    vs = qg / max(porosity ** 0.5, 0.01)
    drag = vs * (1 - porosity) ** 2 / max(porosity ** 3, 1e-4)
    resist = max(cohesion_psi * np.cos(phi_rad) + 0.5 * drag * np.sin(phi_rad), 1.0)
    base = 0.0015 * excess ** 1.2 * drag ** 0.7 / resist ** 0.5
    clay_factor = 1.0 + 3.5 * clay_content
    perm_factor = (permeability / 100.0) ** 0.25
    rate = base * clay_factor * perm_factor
    noise = rng.lognormal(mean=0.0, sigma=0.25)
    return float(np.clip(rate * noise, 0.0, 500.0))   # kg/day


# ---------------------------------------------------------------------------
# Production time-series
# ---------------------------------------------------------------------------

def _generate_timeseries(static: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, w in static.iterrows():
        pi_psi = w['_pi_psi']
        cdp_psi = w['_cdp_psi']
        cohesion_psi = w['_cohesion_psi']

        bhfp_init_psi = pi_psi * rng.uniform(0.65, 0.85)
        cum_prod = 0.0
        depletion_rate = pi_psi / (w.ogip_bscf * rng.uniform(15, 30))

        for t in range(TIME_STEPS):
            p_res_psi = max(pi_psi - depletion_rate * cum_prod, pi_psi * 0.20)

            if t < 6:
                choke = 32 + t * 4
            elif t < 28:
                choke = rng.integers(48, 64)
            else:
                choke = max(32, 64 - (t - 28) * 2)
            choke = int(np.clip(choke, 16, 64))

            drawdown_frac = (choke / 64.0) ** 1.5
            bhfp_psi = max(p_res_psi * (1.0 - 0.45 * drawdown_frac), 200.0)
            drawdown_psi = p_res_psi - bhfp_psi

            # Gas Darcy IPR (simplified): Qg in Mscfd, divide by 1000 → MMscfd
            # 141.2 × Bg × mu × ln(re/rw): Bg≈0.012 Rcf/scf for gas at reservoir
            qg = (w.permeability_md * drawdown_psi * (choke / 64.0)) / (
                141.2 * 0.012 * 0.018 * np.log(2200 / 0.328) * 1000.0
            )
            qg = float(np.clip(qg * rng.uniform(0.85, 1.15), 0.1, 60.0))

            wc = float(np.clip(0.01 + 0.40 * (cum_prod / max(w.ogip_bscf, 1)), 0.0, 0.35))
            cum_prod += qg * 30.4 / 1000.0

            # ── Onset: probabilistic sigmoid near CDP boundary ────────────────
            # A hard step-function label (drawdown > CDP → 1 else 0) forces the
            # classifier to always output 100% when excess is positive, no matter
            # how small.  Using a sigmoid gives it a proper gradient to learn from.
            drawdown_bar  = drawdown_psi * PSI_TO_BAR
            excess_bar    = drawdown_bar - w.cdp_bar
            # Transition width = 20% of CDP (±1 CDP unit spans 0→100%).
            # Physically represents uncertainty in CDP estimation (±10-20%).
            trans_width   = max(w.cdp_bar * 0.20, 1.5)
            prob_onset    = float(1.0 / (1.0 + np.exp(-excess_bar / trans_width)))
            onset         = int(rng.random() < prob_onset)

            # ── Sand rate: physics + choke surface-restriction factor ──────────
            # Smaller choke → less sand passes through to surface (physical restriction).
            # Exponent 0.35 is empirically calibrated: a 50% choke (32/64) gives
            # factor=0.78, meaning ~22% reduction in surface-measured sand rate.
            choke_surface = (choke / 64.0) ** 0.35

            sand_rate_kg_day = _physics_sand_rate_psi(
                drawdown_psi, cdp_psi, qg, w.porosity, w.permeability_md,
                w.clay_content, w.biot_coeff, cohesion_psi, w.friction_angle_deg,
            ) * w.completion_factor * choke_surface

            # When onset=0 (probabilistically assigned even if excess>0), the
            # measured sand rate is dominated by background noise — scale accordingly.
            if onset == 0:
                sand_rate_kg_day = min(sand_rate_kg_day * prob_onset,
                                       rng.exponential(0.05))

            sand_rate_g_s = sand_rate_kg_day / 86.4   # kg/day → g/s

            # Acoustic sensor: only ~55% of time-steps have a sensor deployed.
            # When sensor is absent, reading is 0 regardless of true sand rate.
            # This prevents the model from treating acoustic=0 as proof of no sanding.
            gas_vol_m3_day = qg * 28316.85
            if rng.random() < 0.55:
                acoustic_ppm = float(
                    np.clip((sand_rate_kg_day * 1000.0 / max(gas_vol_m3_day, 1.0)) * 1000.0
                            * rng.lognormal(0.0, 0.30), 0.0, 500.0)
                )
            else:
                acoustic_ppm = 0.0   # sensor not deployed

            records.append({
                'well_id': w.well_id,
                'time_step': t,
                # Dynamic — pressure in bar
                'qg_mmscfd': round(qg, 3),
                'bhfp_bar': round(bhfp_psi * PSI_TO_BAR, 3),
                'whfp_bar': round(bhfp_psi * PSI_TO_BAR * rng.uniform(0.62, 0.78), 3),
                'pi_bar': round(p_res_psi * PSI_TO_BAR, 3),
                'drawdown_bar': round(drawdown_psi * PSI_TO_BAR, 3),
                'water_cut_frac': round(wc, 4),
                'choke_size_64ths': choke,
                'cumulative_prod_bscf': round(cum_prod, 4),
                'acoustic_sand_ppm': round(acoustic_ppm, 3),
                # Static (bar)
                'ucs_bar': w.ucs_bar,
                'porosity': w.porosity,
                'permeability_md': w.permeability_md,
                'grain_size_d50_mm': w.grain_size_d50_mm,
                'clay_content': w.clay_content,
                'vsh': w.vsh,
                'friction_angle_deg': w.friction_angle_deg,
                'cohesion_bar': w.cohesion_bar,
                'biot_coeff': w.biot_coeff,
                'cdp_bar': w.cdp_bar,
                'temp_r': w.temp_r,
                'z_factor': 0.85,
                'n_perfs': w.n_perfs,
                'perf_diam_in': w.perf_diam_in,
                'ogip_bscf': w.ogip_bscf,
                'completion_type': int(w.completion_type),
                'completion_factor': w.completion_factor,
                # Targets
                'sand_onset': int(onset),
                'sand_rate_g_s': round(sand_rate_g_s, 6),
            })

    return pd.DataFrame(records)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def generate(save: bool = True) -> pd.DataFrame:
    print("Generating static well properties...")
    static = _generate_well_static()

    print(f"Simulating {N_WELLS} wells × {TIME_STEPS} time steps...")
    ts = _generate_timeseries(static)

    onset_pct = ts['sand_onset'].mean() * 100
    print(f"Dataset: {len(ts)} rows | Sand onset: {onset_pct:.1f}% | "
          f"Median sand rate: {ts['sand_rate_g_s'].median():.5f} g/s")

    if save:
        out = Path(__file__).parent / "synthetic_timeseries.csv"
        ts.to_csv(out, index=False)
        print(f"Saved -> {out}")

    return ts


if __name__ == "__main__":
    generate()
