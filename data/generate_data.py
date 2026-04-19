"""
Synthetic data generator for the sand production predictive model.

Generates physics-consistent training data by:
  1. Sampling realistic formation/geomechanical properties per well
  2. Simulating monthly production time-steps with depletion
  3. Labelling sand onset via CDP (Critical Drawdown Pressure)
  4. Computing sand rate using a drag-force physics model with noise

Run: python data/generate_data.py
Outputs: data/synthetic_timeseries.csv
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent.parent))
from src.geomechanics import compute_cdp, sanding_onset_physics

np.random.seed(42)
rng = np.random.default_rng(42)

N_WELLS = 80
TIME_STEPS = 40          # monthly time steps per well


# ---------------------------------------------------------------------------
# Static well properties
# ---------------------------------------------------------------------------

def _generate_well_static() -> pd.DataFrame:
    depth = rng.uniform(6000, 14000, N_WELLS)   # ft

    # Geomechanics
    ucs = rng.uniform(1000, 9000, N_WELLS)       # psi
    young_mod = rng.uniform(5e5, 5e6, N_WELLS)   # psi
    poisson = rng.uniform(0.15, 0.35, N_WELLS)
    fric_angle = rng.uniform(22, 40, N_WELLS)    # degrees
    cohesion = ucs * rng.uniform(0.06, 0.14, N_WELLS)
    biot = rng.uniform(0.60, 0.95, N_WELLS)

    # Petrophysics
    porosity = rng.uniform(0.10, 0.32, N_WELLS)
    perm = 10 ** rng.uniform(0.0, 3.0, N_WELLS)  # mD (log-uniform 1–1000)
    d50 = rng.uniform(0.05, 0.50, N_WELLS)        # mm grain size
    clay = rng.uniform(0.02, 0.28, N_WELLS)
    vsh = rng.uniform(0.05, 0.40, N_WELLS)

    # In-situ stresses
    obg = rng.uniform(0.88, 1.05, N_WELLS)        # psi/ft overburden gradient
    sigma_v = obg * depth
    k0 = rng.uniform(0.50, 0.88, N_WELLS)
    sigma_H = k0 * sigma_v * rng.uniform(1.0, 1.25, N_WELLS)
    sigma_h = k0 * sigma_v * rng.uniform(0.75, 1.0, N_WELLS)

    # Pore pressure
    ppg = rng.uniform(0.43, 0.54, N_WELLS)
    pi = ppg * depth

    # OGIP estimate (Bscf) — roughly correlated with perm and area
    ogip = rng.uniform(100, 800, N_WELLS)

    # CDP per well
    cdp = np.array([
        compute_cdp(ucs[i], fric_angle[i], biot[i], poisson[i],
                    sigma_h[i], sigma_H[i], pi[i])
        for i in range(N_WELLS)
    ])

    return pd.DataFrame({
        'well_id': [f'WELL-{i+1:03d}' for i in range(N_WELLS)],
        'depth_ft': depth,
        'ucs_psi': ucs,
        'young_modulus_psi': young_mod,
        'poisson_ratio': poisson,
        'friction_angle_deg': fric_angle,
        'cohesion_psi': cohesion,
        'biot_coeff': biot,
        'porosity': porosity,
        'permeability_md': perm,
        'grain_size_d50_mm': d50,
        'clay_content': clay,
        'vsh': vsh,
        'sigma_v_psi': sigma_v,
        'sigma_H_psi': sigma_H,
        'sigma_h_psi': sigma_h,
        'pi_psi': pi,
        'ogip_bscf': ogip,
        'cdp_psi': cdp,
        'temp_r': 560 + depth * 0.012,   # geothermal gradient
    })


# ---------------------------------------------------------------------------
# Production time-series
# ---------------------------------------------------------------------------

def _physics_sand_rate(drawdown, cdp, qg, porosity, permeability,
                       clay_content, biot, cohesion, fric_angle):
    """Physics-informed sand rate (kg/day) given operating conditions."""
    excess = max(0.0, drawdown - cdp)
    if excess < 1e-3:
        return rng.exponential(0.002)   # background noise only

    phi_rad = np.radians(fric_angle)
    # Superficial velocity proxy
    vs = qg / max(porosity ** 0.5, 0.01)
    # Ergun drag index
    drag = vs * (1 - porosity) ** 2 / max(porosity ** 3, 1e-4)
    # Resistance (Mohr-Coulomb)
    resist = max(cohesion * np.cos(phi_rad) + 0.5 * drag * np.sin(phi_rad), 1.0)
    # Base sand rate proportional to excess drawdown and drag
    base = 0.008 * excess ** 1.2 * drag ** 0.7 / resist ** 0.5
    # Formation multipliers
    clay_factor = 1.0 + 3.5 * clay_content
    perm_factor = (permeability / 100.0) ** 0.25
    rate = base * clay_factor * perm_factor
    # Add log-normal noise
    noise = rng.lognormal(mean=0.0, sigma=0.25)
    return float(np.clip(rate * noise, 0.0, 500.0))


def _generate_timeseries(static: pd.DataFrame) -> pd.DataFrame:
    records = []
    for _, w in static.iterrows():
        # Initial BHFP = Pi * (0.65–0.85) — varies by well deliverability
        bhfp_init = w.pi_psi * rng.uniform(0.65, 0.85)
        cum_prod = 0.0
        # Monthly depletion rate in psi
        depletion_rate = w.pi_psi / (w.ogip_bscf * rng.uniform(15, 30))

        for t in range(TIME_STEPS):
            # Current reservoir pressure (declining with depletion)
            p_res = max(w.pi_psi - depletion_rate * cum_prod, w.pi_psi * 0.20)

            # Operator choke strategy: ramp up then plateau then decline
            if t < 6:
                choke = 32 + t * 4          # ramp up
            elif t < 28:
                choke = rng.integers(48, 64) # plateau with variation
            else:
                choke = max(32, 64 - (t - 28) * 2)  # decline phase
            choke = int(np.clip(choke, 16, 64))

            # BHFP responds to choke (simplified IPR)
            drawdown_frac = (choke / 64.0) ** 1.5
            bhfp = max(p_res * (1.0 - 0.55 * drawdown_frac), 200.0)
            drawdown = p_res - bhfp

            # Gas rate (Darcy-Forchheimer)
            qg = (w.permeability_md * drawdown * (choke / 64.0)) / (
                141.2 * 0.018 * np.log(2200 / 0.328)
            )
            qg = float(np.clip(qg * rng.uniform(0.85, 1.15), 0.1, 20.0))

            # Water cut increases with depletion
            wc = float(np.clip(0.01 + 0.40 * (cum_prod / max(w.ogip_bscf, 1)), 0.0, 0.35))

            cum_prod += qg * 30.4 / 1000.0  # monthly MMscf → Bscf

            # Sand onset label and rate
            onset = sanding_onset_physics(p_res, bhfp, w.cdp_psi)
            sand_rate = _physics_sand_rate(
                drawdown, w.cdp_psi, qg, w.porosity, w.permeability_md,
                w.clay_content, w.biot_coeff, w.cohesion_psi, w.friction_angle_deg,
            )

            records.append({
                'well_id': w.well_id,
                'time_step': t,
                # Dynamic
                'qg_mmscfd': round(qg, 3),
                'bhfp_psi': round(bhfp, 1),
                'pi_psi': round(p_res, 1),
                'drawdown_psi': round(drawdown, 1),
                'water_cut_frac': round(wc, 4),
                'choke_size_64ths': choke,
                'cumulative_prod_bscf': round(cum_prod, 4),
                # Static (from well)
                'ucs_psi': w.ucs_psi,
                'porosity': w.porosity,
                'permeability_md': w.permeability_md,
                'grain_size_d50_mm': w.grain_size_d50_mm,
                'clay_content': w.clay_content,
                'vsh': w.vsh,
                'friction_angle_deg': w.friction_angle_deg,
                'cohesion_psi': w.cohesion_psi,
                'biot_coeff': w.biot_coeff,
                'cdp_psi': w.cdp_psi,
                'temp_r': w.temp_r,
                'z_factor': 0.85,
                'n_perfs': 4,
                'ogip_bscf': w.ogip_bscf,
                # Targets
                'sand_onset': int(onset),
                'sand_rate_kg_day': round(sand_rate, 4),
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
          f"Median sand rate: {ts['sand_rate_kg_day'].median():.3f} kg/day")

    if save:
        out = Path(__file__).parent / "synthetic_timeseries.csv"
        ts.to_csv(out, index=False)
        print(f"Saved → {out}")

    return ts


if __name__ == "__main__":
    generate()
