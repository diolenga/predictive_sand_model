"""
Feature engineering for the sand production predictive model.

Computes physics-derived features (superficial velocity, drag force index,
drawdown ratio, depletion index) that augment raw production data.
"""

import numpy as np
import pandas as pd

# Perforation geometry constants
N_PERFS_DEFAULT = 4        # shots per foot (spf), default
PERF_RADIUS_IN = 0.25      # perforation tunnel radius, inches
PERF_LENGTH_FT = 1.0       # perforation tunnel length, ft
GAS_VISCOSITY_CP = 0.018   # typical gas viscosity at reservoir conditions

# Unit conversion
MMSCFD_TO_RES_BPDAY = 1e6 / 5.615  # surface scf/day → res ft³/day @ reservoir conditions


def superficial_velocity(qg_mmscfd, pi_psi, bhfp_psi, temp_r, z_factor,
                         n_perfs=N_PERFS_DEFAULT, perf_radius_in=PERF_RADIUS_IN):
    """
    Compute superficial gas velocity at perforation face (ft/s).

    Converts surface rate to reservoir volumetric rate, then divides by
    total perforation cross-sectional area.
    """
    p_avg = (pi_psi + bhfp_psi) / 2.0
    p_sc = 14.7       # psi standard conditions
    t_sc = 520.0      # °R standard conditions

    # Reservoir volumetric rate (ft³/s)
    q_res_ft3_s = (qg_mmscfd * 1e6 * p_sc * temp_r * z_factor) / (t_sc * p_avg * 86400.0)

    # Total perforation area (ft²)
    r_ft = perf_radius_in / 12.0
    area_total = n_perfs * np.pi * r_ft ** 2

    if area_total < 1e-9:
        return 0.0
    return q_res_ft3_s / area_total


def drag_force_index(vs_ft_s, porosity, mu_cp=GAS_VISCOSITY_CP):
    """
    Dimensionless drag force index from Ergun-Forchheimer equation.
    F_drag ∝ μ_g · v_s · (1-φ)² / φ³
    """
    if porosity <= 0 or porosity >= 1:
        return 0.0
    return mu_cp * vs_ft_s * (1.0 - porosity) ** 2 / porosity ** 3


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add derived physics features to a production dataframe.

    Expected input columns (subset):
        qg_mmscfd, bhfp_psi, pi_psi, porosity, permeability_md,
        clay_content, cumulative_prod_bscf, choke_size_64ths,
        water_cut_frac, temp_r, z_factor, n_perfs, ucs_psi,
        friction_angle_deg, cohesion_psi, biot_coeff, cdp_psi
    """
    df = df.copy()

    # Drawdown and pressure ratios
    df['drawdown_psi'] = df['pi_psi'] - df['bhfp_psi']
    df['drawdown_ratio'] = df['drawdown_psi'] / df['pi_psi'].clip(lower=1.0)
    df['excess_drawdown_psi'] = (df['drawdown_psi'] - df['cdp_psi']).clip(lower=0.0)
    df['cdp_margin'] = df['cdp_psi'] - df['drawdown_psi']  # negative = beyond CDP

    # Depletion index (normalised cumulative production)
    ogip_bscf = df.get('ogip_bscf', pd.Series(500.0, index=df.index))
    df['depletion_index'] = df['cumulative_prod_bscf'] / ogip_bscf.clip(lower=1.0)

    # Superficial velocity
    temp_r = df.get('temp_r', pd.Series(620.0, index=df.index))
    z_factor = df.get('z_factor', pd.Series(0.85, index=df.index))
    n_perfs = df.get('n_perfs', pd.Series(N_PERFS_DEFAULT, index=df.index))
    df['vs_ft_s'] = [
        superficial_velocity(row.qg_mmscfd, row.pi_psi, row.bhfp_psi,
                             temp_r.iloc[i], z_factor.iloc[i], n_perfs.iloc[i])
        for i, row in enumerate(df.itertuples())
    ]

    # Drag force index
    df['drag_force_idx'] = df.apply(
        lambda r: drag_force_index(r.vs_ft_s, r.porosity), axis=1
    )

    # Permeability-velocity interaction (Darcy-Forchheimer link)
    df['perm_velocity'] = df['permeability_md'] * df['vs_ft_s']

    # Choke opening fraction
    df['choke_fraction'] = df['choke_size_64ths'] / 64.0

    # Clay weakening index
    df['clay_weakness'] = df['clay_content'] * (1.0 + df['vsh'])

    # Flow regime indicator (dimensionless Reynolds-like number)
    df['flow_regime'] = df['qg_mmscfd'] * df['permeability_md'] / df['drawdown_psi'].clip(lower=1.0)

    return df


FEATURE_COLS = [
    'qg_mmscfd', 'bhfp_psi', 'drawdown_psi', 'drawdown_ratio',
    'excess_drawdown_psi', 'cdp_margin', 'water_cut_frac',
    'cumulative_prod_bscf', 'depletion_index', 'choke_fraction',
    'ucs_psi', 'porosity', 'permeability_md', 'clay_content',
    'vsh', 'friction_angle_deg', 'cohesion_psi', 'biot_coeff',
    'grain_size_d50_mm', 'vs_ft_s', 'drag_force_idx',
    'perm_velocity', 'clay_weakness', 'flow_regime',
]
