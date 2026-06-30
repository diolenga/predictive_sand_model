"""
Geomechanical calculations for sand production onset prediction.

Implements the Mohr-Coulomb-based Critical Drawdown Pressure (CDP) and
associated wellbore stability functions.

All pressure parameters are in **bar**.
"""

import numpy as np


def compute_cdp(ucs_bar, friction_angle_deg, biot_coeff, poisson_ratio,
                sigma_h_bar=None, sigma_H_bar=None, pi_bar=None):
    """
    Compute Critical Drawdown Pressure (CDP) in bar.

    Uses the simplified Mohr-Coulomb perforation stability criterion:

        CDP = UCS / (biot * (1 + sin(phi)) * stress_conc_factor)

    Calibrated to reproduce field-observed CDP ranges:
        Weak sandstone  (UCS < 138 bar):  CDP ~  14-55 bar
        Medium sand     (UCS 138-345 bar): CDP ~  55-170 bar
        Strong sand     (UCS > 345 bar):   CDP ~ 170-415 bar

    Sanding onset when (Pi - BHFP) > CDP.

    Parameters
    ----------
    ucs_bar           : Unconfined Compressive Strength (bar)
    friction_angle_deg: Internal friction angle (degrees)
    biot_coeff        : Biot poroelastic coefficient (0-1)
    poisson_ratio     : Poisson's ratio (unused — kept for API compatibility)
    sigma_h_bar       : Min horizontal stress (optional, used for stress-ratio correction)
    sigma_H_bar       : Max horizontal stress (optional)
    pi_bar            : Initial reservoir pressure (optional, for sanity clamping)
    """
    phi = np.radians(friction_angle_deg)
    sin_phi = np.sin(phi)

    # Stress concentration factor at perforation tip (Kirsch-based, ~1.8 for typical perfs)
    stress_conc = 1.8

    # Mohr-Coulomb-based CDP for perforation failure
    # CDP = UCS / [alpha * stress_conc * (1 + sin_phi)]
    denom = float(biot_coeff) * stress_conc * (1.0 + sin_phi)
    cdp = ucs_bar / max(denom, 0.01)

    # Apply horizontal stress anisotropy correction if stress data provided
    if sigma_h_bar is not None and sigma_H_bar is not None and sigma_H_bar > 0:
        k_ratio = sigma_h_bar / sigma_H_bar
        # Higher stress anisotropy (k_ratio < 1) increases local stress concentration
        anisotropy_factor = 1.0 + 0.5 * (1.0 - np.clip(k_ratio, 0.5, 1.0))
        cdp = cdp / anisotropy_factor

    # Poroelastic softening: higher biot amplifies pore pressure effect, lowers CDP
    eta = float(biot_coeff) * (1.0 - 2.0 * float(poisson_ratio)) / (1.0 - float(poisson_ratio))
    cdp = cdp * (1.0 - 0.25 * eta)

    # Clamp: physically CDP must be positive and < Pi (can't draw down more than Pi)
    lo = 3.45   # bar (≈ 50 psi)
    hi = float(pi_bar) * 0.90 if pi_bar is not None else 1e9
    return float(np.clip(cdp, lo, hi))


def compute_effective_stress(pi_bar, bhfp_bar, biot_coeff):
    """Effective stress increment from drawdown (bar)."""
    return biot_coeff * (pi_bar - bhfp_bar)


def mohr_coulomb_check(sigma_eff_bar, cohesion_bar, friction_angle_deg, sigma_n_bar):
    """
    Return True when Mohr-Coulomb failure criterion is exceeded.
    tau >= C*cos(phi) + sigma_n*sin(phi)
    """
    phi = np.radians(friction_angle_deg)
    tau_strength = cohesion_bar * np.cos(phi) + sigma_n_bar * np.sin(phi)
    return sigma_eff_bar >= tau_strength


def sanding_onset_physics(pi_bar, bhfp_bar, cdp_bar):
    """Return True when drawdown exceeds CDP -- physics-based onset label."""
    return (pi_bar - bhfp_bar) > cdp_bar
