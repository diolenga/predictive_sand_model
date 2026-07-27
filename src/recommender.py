"""
Layer 3 — Sand Control Recommendation Engine.

Maps predicted sand rate and onset probability to a risk tier, operational
actions, and mechanically-specified sand control equipment with sizes and
dimensions derived from formation grain size (D50).

Screen sizing references
------------------------
• Wire-wrap slot  : D10_formation ≈ D50 × 0.45    (API RP 19D / SPE-18186)
• Mesh aperture   : D50 × 0.35                    (conservative fine-sand rule)
• Gravel pack     : gravel D50 = 5–6 × D50_form   (Saucier 1974, JPT Dec 1974)
• GP screen slot  : 60 % of gravel D_min           (industry standard)
• Sand sleeve     : inner screen slot = wire-wrap rule; ports sized for ~0.4 bar ΔP
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List

# ── Grain-size / screen-sizing tables ────────────────────────────────────────

# Standard wire-wrap slot widths [mm] — Johnson / API catalog
_SLOTS_MM = [
    0.08, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35,
    0.40, 0.50, 0.60, 0.75, 1.00, 1.25, 1.50, 2.00,
]

# Gravel-pack grades: (label, D_min mm, D_max mm, D50 mm)
_GRAVEL_GRADES = [
    ("6/12 mesh",  1.68, 3.36, 2.52),
    ("8/16 mesh",  1.19, 2.38, 1.79),
    ("10/20 mesh", 0.84, 2.00, 1.42),
    ("16/20 mesh", 0.84, 1.19, 1.00),
    ("20/40 mesh", 0.42, 0.84, 0.63),
    ("40/60 mesh", 0.25, 0.42, 0.34),
    ("40/70 mesh", 0.21, 0.42, 0.32),
]


def _nearest_slot(target_mm: float) -> float:
    """Round up to the nearest standard wire-wrap slot size."""
    for s in _SLOTS_MM:
        if s >= target_mm:
            return s
    return _SLOTS_MM[-1]


def _select_gravel(target_d50_mm: float):
    return min(_GRAVEL_GRADES, key=lambda g: abs(g[3] - target_d50_mm))


def screen_sizing(d50_mm: float, permeability_md: float = 100.0) -> Dict[str, Any]:
    """
    Return a full mechanical specification dict for all sand control options
    sized to the formation D50 grain size.

    All dimensions are for a typical MB4-type well in 7-in casing with a
    4-1/2-in production liner. Confirm OD against the actual completion string
    before procurement.
    """
    d50 = max(float(d50_mm), 0.05)   # 50 µm floor

    # ── Wire-wrap screen (Johnson / V-wire keystone) ──────────────────────────
    # D10 ≈ D50 × 0.45 for moderately sorted reservoir sand
    ww_slot_mm  = _nearest_slot(max(d50 * 0.45, 0.08))
    ww_slot_µm  = int(ww_slot_mm * 1000)
    ww_od_in    = 3.5                              # fits inside 4-1/2-in liner
    ww_od_mm    = round(ww_od_in * 25.4, 1)       # 88.9 mm
    ww_id_mm    = round((ww_od_in - 2 * 0.22) * 25.4, 1)  # ~78.0 mm (wall ≈ 5.6 mm)

    # ── Premium multi-layer mesh screen ──────────────────────────────────────
    mesh_µm     = int(max(d50 * 350, 60))          # ≥60 µm practical limit
    mesh_layers = 5 if d50 < 0.15 else 4           # extra layer for very fine sand
    mesh_od_mm  = ww_od_mm                         # same OD family

    # ── Sand sleeve (mechanical open/close ICD-type) ──────────────────────────
    # Outer sleeve with ports; inner screen for sand retention
    sleeve_od_mm      = round((ww_od_in + 0.375) * 25.4, 1)   # ≈98.4 mm
    sleeve_port_count = 12                                      # ports/joint
    # Port dia chosen to give ~0.4 bar ΔP at typical gas rate
    sleeve_port_dia_mm = 14.0 if permeability_md >= 50 else 10.0

    # ── Gravel pack (Saucier 1974: D50_gravel = 5–6 × D50_formation) ─────────
    gp_label, gp_dmin, gp_dmax, gp_d50 = _select_gravel(d50 * 5.5)
    gp_slot_mm  = _nearest_slot(0.60 * gp_dmin)
    gp_slot_µm  = int(gp_slot_mm * 1000)

    # ── Expandable sand screen (ESS) ─────────────────────────────────────────
    ess_pre_od_mm  = round(ww_od_mm * 0.80, 1)    # pre-expansion (run-in)
    ess_post_od_mm = ww_od_mm + 8                  # post-expansion (anchored)

    return {
        "wire_wrap_screen": {
            "type":              "Johnson V-wire keystone screen",
            "slot_width_mm":     ww_slot_mm,
            "slot_width_microns": ww_slot_µm,
            "od_in":             ww_od_in,
            "od_mm":             ww_od_mm,
            "id_mm":             ww_id_mm,
            "wall_thickness_mm": round((ww_od_mm - ww_id_mm) / 2, 1),
            "joint_length_m":    12.0,
            "wire_material":     "316L Stainless Steel V-wire",
            "base_pipe":         "API 5CT — Carbon Steel base pipe",
            "note":              f"Sized for D10 ≈ {d50*0.45:.3f} mm; rounded to {ww_slot_mm} mm standard slot",
        },
        "mesh_screen": {
            "type":             "Premium sintered multi-layer mesh screen",
            "aperture_microns": mesh_µm,
            "aperture_mm":      round(mesh_µm / 1000, 3),
            "od_mm":            mesh_od_mm,
            "filter_layers":    mesh_layers,
            "layer_description": (
                "Layer 1: Drainage wire mesh | "
                "Layer 2: Coarse sintered filter | "
                "Layer 3: Fine sintered filter | "
                + ("Layer 4: Ultra-fine barrier | " if d50 < 0.15 else "")
                + "Outer: Protective shroud mesh"
            ),
            "material":         "316L SS sintered mesh",
            "joint_length_m":   12.0,
            "note":             f"Aperture = D50 × 0.35 = {d50*0.35:.3f} mm; rounded to {mesh_µm} µm",
        },
        "sand_sleeve": {
            "type":                      "Mechanical sand control sleeve (open/close)",
            "od_mm":                     sleeve_od_mm,
            "inner_screen_slot_mm":      ww_slot_mm,
            "inner_screen_slot_microns": ww_slot_µm,
            "inner_screen_od_mm":        ww_od_mm,
            "sleeve_length_m":           1.5,
            "port_count_per_joint":      sleeve_port_count,
            "port_diameter_mm":          sleeve_port_dia_mm,
            "total_port_area_mm2":       round(sleeve_port_count * 3.14159 * (sleeve_port_dia_mm / 2) ** 2, 0),
            "actuation":                 "Ball-drop or mechanical shift tool (open / close)",
            "material":                  "4130 Carbon Steel body / 316L SS inner screen",
            "note":                      (
                f"Port ΔP ≈ 0.3–0.5 bar at {round(permeability_md/10)*10:.0f} mD. "
                "Install one sleeve per zone interval for zonal control."
            ),
        },
        "gravel_pack": {
            "type":               "Downhole gravel pack (conventional or high-rate water pack)",
            "gravel_grade":       gp_label,
            "gravel_d50_mm":      round(gp_d50, 3),
            "gravel_d_range_mm":  f"{gp_dmin:.3f} – {gp_dmax:.3f}",
            "saucier_factor":     "5.5 × D50_formation",
            "screen_slot_mm":     gp_slot_mm,
            "screen_slot_microns": gp_slot_µm,
            "screen_od_mm":       ww_od_mm,
            "joint_length_m":     12.0,
            "carrier_fluid":      "Brine (gravel pack fluid) or clean KCl",
            "note":               (
                f"Gravel {gp_label} (D50={gp_d50:.3f} mm) retained by "
                f"{gp_slot_µm} µm screen slot (60 % of D_min={gp_dmin:.3f} mm)"
            ),
        },
        "frac_pack": {
            "type":                "Frac-pack (fracturing + gravel pack combined)",
            "proppant_grade":      gp_label,
            "proppant_d50_mm":     round(gp_d50, 3),
            "screen_slot_mm":      gp_slot_mm,
            "screen_slot_microns": gp_slot_µm,
            "screen_od_mm":        ww_od_mm,
            "recommended_for":     "k < 20 mD or highly heterogeneous formation",
            "note":                (
                "Tip screen-out frac: pump gravel until screen-out, "
                "then reverse to pack annulus. Use high-strength 20/40 proppant."
            ),
        },
        "expandable_screen": {
            "type":               "Expandable Sand Screen (ESS)",
            "pre_expansion_od_mm": ess_pre_od_mm,
            "post_expansion_od_mm": ess_post_od_mm,
            "slot_microns":       mesh_µm,
            "material":           "Expandable base pipe + woven mesh filter",
            "note":               "Use where wellbore is non-circular or irregular. ESS conforms to wellbore wall.",
        },
    }


# ── Risk thresholds (API RP 19D equivalents in g/s) ──────────────────────────
# 0.1 pptb ≈ 0.002 g/s | 1.0 pptb ≈ 0.02 g/s | 5.0 pptb ≈ 0.1 g/s | 20 pptb ≈ 0.4 g/s
_LOW_GS      = 0.002
_MODERATE_GS = 0.02
_HIGH_GS     = 0.1
_SEVERE_GS   = 0.4


# ── Dataclass ─────────────────────────────────────────────────────────────────

@dataclass
class Recommendation:
    sand_rate_g_s:      float
    onset_probability:  float
    risk_level:         str
    risk_color:         str
    actions:            List[str]
    mechanisms:         List[str]
    allowable_qg_mmscfd: float
    alert_message:      str = ""
    control_specs:      Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return {
            "sand_rate_g_s":          round(self.sand_rate_g_s, 4),
            "onset_probability_pct":  round(self.onset_probability * 100, 1),
            "risk_level":             self.risk_level,
            "actions":                self.actions,
            "mechanisms":             self.mechanisms,
            "allowable_qg_mmscfd":    round(self.allowable_qg_mmscfd, 2),
            "alert":                  self.alert_message,
            "control_specs":          self.control_specs,
        }


# ── Main recommendation function ──────────────────────────────────────────────

def get_recommendation(
    sand_rate_g_s:       float,
    onset_probability:   float,
    current_qg_mmscfd:   float,
    msfr_mmscfd:         float,
    clay_content:        float = 0.0,
    cumulative_prod_bscf: float = 0.0,
    d50_mm:              float = 0.25,
    permeability_md:     float = 100.0,
) -> Recommendation:
    """
    Generate a sand control recommendation from predicted rate and onset probability.

    Includes mechanically-specified equipment (slot sizes, ODs, dimensions)
    sized to the formation D50 grain size via screen_sizing().
    """
    rate  = sand_rate_g_s
    specs = screen_sizing(d50_mm, permeability_md)

    ww  = specs["wire_wrap_screen"]
    ms  = specs["mesh_screen"]
    sl  = specs["sand_sleeve"]
    gp  = specs["gravel_pack"]
    fp  = specs["frac_pack"]
    ess = specs["expandable_screen"]

    # Convenience short-labels used inside mechanism strings
    ww_desc  = (f"Wire-wrap screen — slot {ww['slot_width_microns']} µm "
                f"({ww['slot_width_mm']} mm) | OD {ww['od_mm']} mm ({ww['od_in']} in)")
    ms_desc  = (f"Premium mesh screen — aperture {ms['aperture_microns']} µm "
                f"| OD {ms['od_mm']} mm | {ms['filter_layers']}-layer sintered SS")
    sl_desc  = (f"Sand sleeve — OD {sl['od_mm']} mm | inner screen {sl['inner_screen_slot_microns']} µm "
                f"| {sl['port_count_per_joint']} × Ø{sl['port_diameter_mm']} mm ports")
    gp_desc  = (f"Gravel pack — {gp['gravel_grade']} (D50={gp['gravel_d50_mm']} mm) "
                f"+ screen slot {gp['screen_slot_microns']} µm | OD {gp['screen_od_mm']} mm")
    fp_desc  = (f"Frac-pack — {fp['proppant_grade']} proppant "
                f"+ screen slot {fp['screen_slot_microns']} µm")
    ess_desc = (f"Expandable screen (ESS) — Ø{ess['pre_expansion_od_mm']} mm → "
                f"Ø{ess['post_expansion_od_mm']} mm | aperture {ess['slot_microns']} µm")

    # ── Risk tier classification ───────────────────────────────────────────────
    if rate < _LOW_GS and onset_probability < 0.3:
        risk_level = "LOW"
        risk_color = "green"
        actions = [
            "Continue current production rate.",
            "Maintain routine sand monitoring (weekly sand pot checks).",
            "Log WHFP and BHFP trends.",
        ]
        mechanisms = []
        selected_specs = {}
        alert = ""

    elif rate < _MODERATE_GS or onset_probability < 0.5:
        risk_level = "MODERATE"
        risk_color = "yellow"
        actions = [
            f"Reduce choke by 10–15 % (target Qg ≤ {msfr_mmscfd:.1f} MMscfd).",
            "Increase sand sampling frequency to daily.",
            "Monitor erosion probes on flowline bends.",
            "Consider installing sand sleeve for early zonal isolation.",
            "Trend BHFP — check for accelerating depletion.",
        ]
        mechanisms = [
            "Rate / drawdown management (choke restriction)",
            sl_desc,
        ]
        selected_specs = {
            "sand_sleeve": sl,
            "wire_wrap_screen": ww,
        }
        alert = "Moderate sand risk — choke reduction recommended."

    elif rate < _HIGH_GS or onset_probability < 0.75:
        risk_level = "HIGH"
        risk_color = "orange"
        actions = [
            f"Reduce to MSFR ({msfr_mmscfd:.1f} MMscfd) immediately.",
            "Inspect downhole screen for erosion.",
            "Replace eroded screen with wire-wrap or premium mesh screen.",
            "Install sand sleeve(s) for zonal rate control.",
            "Deploy continuous sand detection probe.",
            "Evaluate velocity string to lower wellbore velocity.",
        ]
        mechanisms = [
            "Reduce to Maximum Sand-Free Rate (MSFR)",
            ww_desc,
            ms_desc,
            sl_desc,
        ]
        selected_specs = {
            "wire_wrap_screen": ww,
            "mesh_screen":      ms,
            "sand_sleeve":      sl,
        }
        if clay_content > 0.05:
            mechanisms.append("Clay stabiliser treatment (clay content > 5 %)")
        alert = "HIGH sand risk — reduce rate to MSFR."

    elif rate < _SEVERE_GS:
        risk_level = "SEVERE"
        risk_color = "red"
        actions = [
            "Shut in well or reduce to minimum stable rate.",
            "Run wireline sand bailer / coiled tubing cleanout.",
            "Install premium mesh screen or wire-wrap screen on workover.",
            f"Gravel pack with {gp['gravel_grade']} — screen slot {gp['screen_slot_microns']} µm.",
            "Evaluate frac-pack if k < 20 mD.",
            "Submit workover AFE — sand control completion required.",
        ]
        mechanisms = [
            gp_desc,
            fp_desc,
            ms_desc,
            sl_desc,
        ]
        selected_specs = {
            "gravel_pack":   gp,
            "frac_pack":     fp,
            "mesh_screen":   ms,
            "sand_sleeve":   sl,
        }
        alert = "SEVERE sand production — shut-in or workover required."

    else:
        risk_level = "CRITICAL"
        risk_color = "darkred"
        actions = [
            "Emergency shut-in immediately.",
            "Run coiled tubing cleanout before restart.",
            "Conduct full well integrity inspection.",
            f"Mandatory workover: gravel pack ({gp['gravel_grade']}) or frac-pack.",
            "Install expandable sand screen if wellbore is non-uniform.",
            "No production restart without mechanical sand control in place.",
        ]
        mechanisms = [
            gp_desc,
            fp_desc,
            ess_desc,
            ms_desc,
        ]
        selected_specs = {
            "gravel_pack":      gp,
            "frac_pack":        fp,
            "expandable_screen": ess,
            "mesh_screen":      ms,
        }
        alert = "CRITICAL — emergency shut-in required. Mandatory workover."

    # Long-producing wells: resin consolidation option
    if cumulative_prod_bscf > 50 and rate > _LOW_GS * 5:
        mechanisms.append(
            "Sand consolidation resin (furfuryl alcohol) — consider for mature well"
        )

    return Recommendation(
        sand_rate_g_s=sand_rate_g_s,
        onset_probability=onset_probability,
        risk_level=risk_level,
        risk_color=risk_color,
        actions=actions,
        mechanisms=mechanisms,
        allowable_qg_mmscfd=msfr_mmscfd,
        alert_message=alert,
        control_specs=selected_specs,
    )
