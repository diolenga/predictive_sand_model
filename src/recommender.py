"""
Layer 3 -- Sand Control Recommendation Engine.

Maps predicted sand rate (g/s) and onset probability to a risk tier,
recommended operational actions, and sand control mechanisms.
"""

from dataclasses import dataclass, field
from typing import List


@dataclass
class Recommendation:
    sand_rate_g_s: float
    onset_probability: float
    risk_level: str
    risk_color: str          # for UI display
    actions: List[str]
    mechanisms: List[str]
    allowable_qg_mmscfd: float
    alert_message: str = ""

    def to_dict(self) -> dict:
        return {
            "sand_rate_g_s": round(self.sand_rate_g_s, 4),
            "onset_probability_pct": round(self.onset_probability * 100, 1),
            "risk_level": self.risk_level,
            "actions": self.actions,
            "mechanisms": self.mechanisms,
            "allowable_qg_mmscfd": round(self.allowable_qg_mmscfd, 2),
            "alert": self.alert_message,
        }


# Risk thresholds in g/s (converted from API RP 19D pptb guidelines)
# 0.1 pptb ≈ 0.002 g/s | 1.0 pptb ≈ 0.02 g/s | 5.0 pptb ≈ 0.1 g/s | 20 pptb ≈ 0.4 g/s
_LOW_GS      = 0.002
_MODERATE_GS = 0.02
_HIGH_GS     = 0.1
_SEVERE_GS   = 0.4


def get_recommendation(
    sand_rate_g_s: float,
    onset_probability: float,
    current_qg_mmscfd: float,
    msfr_mmscfd: float,
    clay_content: float = 0.0,
    cumulative_prod_bscf: float = 0.0,
) -> Recommendation:
    """
    Generate control recommendation from predicted sand rate (g/s) and onset probability.

    Decision matrix based on industry practice (API RP 19D guidelines, g/s equivalents).
    """
    rate = sand_rate_g_s

    # --- Risk classification ---
    if rate < _LOW_GS and onset_probability < 0.3:
        risk_level = "LOW"
        risk_color = "green"
        actions = [
            "Continue current production rate.",
            "Maintain routine sand monitoring (weekly sand pot checks).",
            "Log WHFP and BHFP trends.",
        ]
        mechanisms = []
        alert = ""

    elif rate < _MODERATE_GS or onset_probability < 0.5:
        risk_level = "MODERATE"
        risk_color = "yellow"
        actions = [
            f"Reduce choke by 10-15% (target Qg <= {msfr_mmscfd:.1f} MMscfd).",
            "Increase sand sampling frequency to daily.",
            "Monitor erosion probes on flowline bends.",
            "Trend bottomhole pressure -- check for accelerating depletion.",
        ]
        mechanisms = ["Rate / drawdown management (choke restriction)"]
        alert = "Moderate sand risk -- choke reduction recommended."

    elif rate < _HIGH_GS or onset_probability < 0.75:
        risk_level = "HIGH"
        risk_color = "orange"
        actions = [
            f"Reduce to MSFR ({msfr_mmscfd:.1f} MMscfd) immediately.",
            "Inspect sand liner / downhole screen for erosion.",
            "Deploy continuous sand detection probe.",
            "Evaluate velocity string to lower wellbore velocity.",
        ]
        mechanisms = [
            "Reduce to Maximum Sand-Free Rate (MSFR)",
            "Velocity string installation",
            "Slotted liner inspection",
        ]
        if clay_content > 0.05:
            mechanisms.append("Clay stabiliser treatment (clay content elevated)")
        alert = "HIGH sand risk -- reduce rate to MSFR."

    elif rate < _SEVERE_GS:
        risk_level = "SEVERE"
        risk_color = "red"
        actions = [
            "Shut in well or reduce to minimum stable rate.",
            "Run wireline sand bailer / coiled tubing cleanout.",
            "Evaluate gravel pack or frac-pack completion.",
            "Submit workover AFE -- sand control completion required.",
        ]
        mechanisms = [
            "Gravel pack (sustained > 0.02 g/s for 6+ months)",
            "Frac-pack (if k < 20 mD)",
            "Premium mesh wire-wrap screen (based on D50 grain size)",
        ]
        alert = "SEVERE sand production -- shut-in or workover required."

    else:
        risk_level = "CRITICAL"
        risk_color = "darkred"
        actions = [
            "Emergency shut-in well immediately.",
            "Run coiled tubing cleanout before restart.",
            "Conduct full well integrity inspection.",
            "Mandatory sand control workover before any production restart.",
        ]
        mechanisms = [
            "Emergency shut-in",
            "Coiled tubing cleanout",
            "Mandatory gravel pack / frac-pack workover",
            "Expandable sand screen (ESS) if wellbore non-uniform",
        ]
        alert = "CRITICAL -- emergency shut-in required. Immediate workover."

    # Long-producing wells: flag resin consolidation option
    if cumulative_prod_bscf > 50 and rate > _LOW_GS * 5:
        mechanisms.append("Sand consolidation resin (furfuryl alcohol) -- consider for mature well")

    return Recommendation(
        sand_rate_g_s=sand_rate_g_s,
        onset_probability=onset_probability,
        risk_level=risk_level,
        risk_color=risk_color,
        actions=actions,
        mechanisms=mechanisms,
        allowable_qg_mmscfd=msfr_mmscfd,
        alert_message=alert,
    )
