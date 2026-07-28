"""
Feature engineering for the sand production predictive model.

Computes physics-derived features (superficial velocity, drag force index,
drawdown ratio, depletion index) that augment raw production data.

All pressure values are in **bar**; sand rate targets are in **g/s**.
"""

import numpy as np
import pandas as pd

# Perforation geometry defaults
N_PERFS_DEFAULT = 4       # shots per foot (spf)
PERF_DIAM_DEFAULT = 0.5   # perforation diameter, inches (radius = 0.25 in)
GAS_VISCOSITY_CP = 0.018  # typical gas viscosity at reservoir conditions

# Standard surface pressure in bar (replaces 14.7 psi)
P_SC_BAR = 1.01325

# Completion type encoding → sand control effectiveness factor
# 1.0 = no sand control; lower = more effective
COMPLETION_TYPES = {
    0: "Open Hole",
    1: "Slotted Liner",
    2: "Wire Wrap Screen",
    3: "Gravel Pack",
    4: "Frac Pack",
}

COMPLETION_FACTORS = {
    0: 1.00,
    1: 0.70,
    2: 0.40,
    3: 0.15,
    4: 0.08,
}


def superficial_velocity(qg_mmscfd, pi_bar, bhfp_bar, temp_r, z_factor,
                         n_perfs=N_PERFS_DEFAULT,
                         perf_radius_in=PERF_DIAM_DEFAULT / 2):
    """Compute superficial gas velocity at perforation face (ft/s)."""
    p_avg = (pi_bar + bhfp_bar) / 2.0
    p_sc = P_SC_BAR
    t_sc = 520.0
    q_res_ft3_s = (qg_mmscfd * 1e6 * p_sc * temp_r * z_factor) / (t_sc * p_avg * 86400.0)
    r_ft = perf_radius_in / 12.0
    area_total = n_perfs * np.pi * r_ft ** 2
    if area_total < 1e-9:
        return 0.0
    return q_res_ft3_s / area_total


def drag_force_index(vs_ft_s, porosity, mu_cp=GAS_VISCOSITY_CP):
    """Dimensionless drag force index from Ergun-Forchheimer equation."""
    if porosity <= 0 or porosity >= 1:
        return 0.0
    return mu_cp * vs_ft_s * (1.0 - porosity) ** 2 / porosity ** 3


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived physics features to a production dataframe.

    Required pressure columns (all in bar):
        bhfp_bar, pi_bar, cdp_bar

    New optional input columns (have sensible defaults if absent):
        completion_type  (int 0-4)  → completion_factor
        completion_factor (float)   override direct
        acoustic_sand_ppm (float)   acoustic sensor reading
        whfp_bar         (float)    wellhead flowing pressure (bar)
        perf_diam_in     (float)    perforation diameter inches
        n_perfs          (float)    shots per foot
        temp_r           (float)    reservoir temperature °R
        z_factor         (float)    gas compressibility
        ogip_bscf        (float)    original gas in place
    """
    df = df.copy()

    # Drawdown and pressure ratios (all in bar)
    df['drawdown_bar'] = df['pi_bar'] - df['bhfp_bar']
    df['drawdown_ratio'] = df['drawdown_bar'] / df['pi_bar'].clip(lower=0.1)
    df['excess_drawdown_bar'] = (df['drawdown_bar'] - df['cdp_bar']).clip(lower=0.0)
    df['cdp_margin'] = df['cdp_bar'] - df['drawdown_bar']

    # Depletion index
    ogip_bscf = df.get('ogip_bscf', pd.Series(500.0, index=df.index))
    df['depletion_index'] = df['cumulative_prod_bscf'] / ogip_bscf.clip(lower=1.0)

    # Perforation geometry (user-exposed inputs)
    temp_r = df.get('temp_r', pd.Series(620.0, index=df.index))
    z_factor = df.get('z_factor', pd.Series(0.85, index=df.index))
    n_perfs = df.get('n_perfs', pd.Series(float(N_PERFS_DEFAULT), index=df.index))
    perf_diam = df.get('perf_diam_in', pd.Series(PERF_DIAM_DEFAULT, index=df.index))

    df['vs_ft_s'] = [
        superficial_velocity(row.qg_mmscfd, row.pi_bar, row.bhfp_bar,
                             float(temp_r.iloc[i]), float(z_factor.iloc[i]),
                             float(n_perfs.iloc[i]), float(perf_diam.iloc[i]) / 2.0)
        for i, row in enumerate(df.itertuples())
    ]

    df['drag_force_idx'] = df.apply(
        lambda r: drag_force_index(r.vs_ft_s, r.porosity), axis=1
    )
    df['perm_velocity'] = df['permeability_md'] * df['vs_ft_s']
    df['choke_fraction'] = df['choke_size_64ths'] / 64.0
    # Effective throughput: choke restricts how much sand actually passes to surface.
    # This gives the model an explicit choke×rate signal independent of drawdown.
    df['choke_qg']        = df['qg_mmscfd'] * df['choke_fraction']
    df['choke_drawdown']  = df['drawdown_bar'] * df['choke_fraction']
    df['clay_weakness'] = df['clay_content'] * (1.0 + df['vsh'])
    df['flow_regime'] = (
        df['qg_mmscfd'] * df['permeability_md'] / df['drawdown_bar'].clip(lower=0.01)
    )

    # --- Completion & sensor features ---

    if 'completion_factor' not in df.columns:
        ctype = df.get('completion_type', pd.Series(0, index=df.index))
        df['completion_factor'] = ctype.map(COMPLETION_FACTORS).fillna(1.0)

    if 'acoustic_sand_ppm' not in df.columns:
        df['acoustic_sand_ppm'] = 0.0

    if 'whfp_bar' not in df.columns:
        df['whfp_bar'] = (df['bhfp_bar'] * 0.70).clip(lower=3.5)

    # Water production proxy (bbl/day): water_cut × gas_rate × unit factor
    df['water_bwpd_proxy'] = df['water_cut_frac'] * df['qg_mmscfd'] * 178.0

    return df


# Features used by Layer 1 (onset classifier) — no acoustic sensor.
# acoustic_sand_ppm is excluded: when missing (= 0, the app default) it would
# dominate and output "no sanding" even at dangerous drawdown levels.
ONSET_FEATURE_COLS = [
    # Core dynamic
    'qg_mmscfd', 'bhfp_bar', 'drawdown_bar', 'drawdown_ratio',
    'excess_drawdown_bar', 'cdp_margin', 'water_cut_frac',
    'cumulative_prod_bscf', 'depletion_index', 'choke_fraction',
    # Choke interaction
    'choke_qg', 'choke_drawdown',
    # Formation / static
    'ucs_bar', 'porosity', 'permeability_md', 'clay_content',
    'vsh', 'friction_angle_deg', 'cohesion_bar', 'biot_coeff',
    'grain_size_d50_mm',
    # Physics-derived
    'vs_ft_s', 'drag_force_idx', 'perm_velocity', 'clay_weakness', 'flow_regime',
    # Completion
    'completion_factor', 'whfp_bar', 'water_bwpd_proxy',
]

# Features used by Layer 2 (rate regressor) — includes acoustic sensor when available.
FEATURE_COLS = ONSET_FEATURE_COLS + ['acoustic_sand_ppm']
