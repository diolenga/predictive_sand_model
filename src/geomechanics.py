"""
Geomechanical calculations for sand production onset prediction.

Implements Mohr-Coulomb failure criterion and Critical Drawdown Pressure (CDP)
based on near-wellbore stress analysis.
"""

import numpy as np


def compute_cdp(ucs_psi, friction_angle_deg, biot_coeff, poisson_ratio,
                sigma_h_psi, sigma_H_psi, pi_psi):
    """
    Compute Critical Drawdown Pressure using Mohr-Coulomb wellbore stability.

    Based on the Drucker-Prager / Mohr-Coulomb formulation for a vertical
    wellbore with perforations (Charlez 1997, Fjaer et al. 2008).

    Returns CDP in psi. Sanding onset when (Pi - BHFP) > CDP.
    """
    phi = np.radians(friction_angle_deg)
    # Mohr-Coulomb friction parameter
    N_phi = (1.0 + np.sin(phi)) / (1.0 - np.sin(phi))
    # Cohesion from UCS: UCS = 2C*cos(phi)/(1-sin(phi)) = 2C*sqrt(N_phi)
    cohesion = ucs_psi / (2.0 * np.sqrt(N_phi))

    # Tangential (hoop) stress at perforation face (far-field elastic solution)
    sigma_theta = 3.0 * sigma_h_psi - sigma_H_psi  # maximum compression

    # Biot poro-elastic contribution factor
    alpha = biot_coeff
    nu = poisson_ratio
    poro_factor = alpha * (1.0 - 2.0 * nu) / (1.0 - nu)

    # CDP: drawdown at which effective hoop stress causes shear failure
    # sigma_theta - alpha*BHFP = N_phi * (sigma_r - alpha*BHFP) + 2C*sqrt(N_phi)
    # sigma_r at perforation wall ≈ 0 (free surface), so:
    # sigma_theta - alpha*(Pi - CDP) = N_phi * (-alpha*(Pi - CDP)) + 2C*sqrt(N_phi)
    # Solve for CDP:
    numerator = sigma_theta - alpha * pi_psi * (1.0 - N_phi) - 2.0 * cohesion * np.sqrt(N_phi)
    denominator = alpha * (N_phi - 1.0) + poro_factor
    if denominator <= 0:
        denominator = 1e-6
    cdp = numerator / denominator
    return float(np.maximum(cdp, 50.0))  # minimum 50 psi CDP


def compute_effective_stress(pi_psi, bhfp_psi, biot_coeff):
    """Effective stress increment from drawdown (psi)."""
    return biot_coeff * (pi_psi - bhfp_psi)


def mohr_coulomb_check(sigma_eff_psi, cohesion_psi, friction_angle_deg, sigma_n_psi):
    """
    Return True when Mohr-Coulomb failure criterion is exceeded.
    τ ≥ C·cos(φ) + σ_n·sin(φ)
    """
    phi = np.radians(friction_angle_deg)
    tau_strength = cohesion_psi * np.cos(phi) + sigma_n_psi * np.sin(phi)
    return sigma_eff_psi >= tau_strength


def sanding_onset_physics(pi_psi, bhfp_psi, cdp_psi):
    """Return True when drawdown exceeds CDP — physics-based onset label."""
    return (pi_psi - bhfp_psi) > cdp_psi
