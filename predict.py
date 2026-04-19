"""
CLI inference for the Sand Production Predictive Model.

Usage examples:

  # Interactive (prompts for each parameter)
  python predict.py

  # Pass parameters directly
  python predict.py --qg 5.2 --bhfp 1450 --pi 3500 --wc 0.03 \
      --cum 12.5 --choke 48 --ucs 3200 --poro 0.22 --perm 85 \
      --clay 0.08 --vsh 0.15 --fric 28 --coh 380 --biot 0.78 \
      --d50 0.18 --cdp 520

  # Sweep Qg range and print operating envelope
  python predict.py --sweep --qg 5.2 --bhfp 1450 --pi 3500 ...
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))
from src.pipeline import SandProductionPipeline

MODELS_DIR = Path("models")


def _check_models():
    if not SandProductionPipeline.models_exist():
        print("No trained models found. Run `python train.py` first.")
        sys.exit(1)


def build_parser():
    p = argparse.ArgumentParser(description="Sand production prediction CLI")
    p.add_argument('--qg',     type=float, help='Gas flow rate (MMscfd)')
    p.add_argument('--bhfp',   type=float, help='Bottomhole flowing pressure (psi)')
    p.add_argument('--pi',     type=float, help='Current reservoir pressure (psi)')
    p.add_argument('--wc',     type=float, help='Water cut (fraction 0–1)')
    p.add_argument('--cum',    type=float, help='Cumulative production (Bscf)')
    p.add_argument('--choke',  type=int,   help='Choke size (64ths of inch, 16–64)')
    p.add_argument('--ucs',    type=float, help='UCS (psi)')
    p.add_argument('--poro',   type=float, help='Porosity (fraction)')
    p.add_argument('--perm',   type=float, help='Permeability (mD)')
    p.add_argument('--clay',   type=float, help='Clay content (fraction)')
    p.add_argument('--vsh',    type=float, help='Shale volume (fraction)')
    p.add_argument('--fric',   type=float, help='Friction angle (degrees)')
    p.add_argument('--coh',    type=float, help='Cohesion (psi)')
    p.add_argument('--biot',   type=float, help='Biot coefficient (0–1)')
    p.add_argument('--d50',    type=float, help='Median grain size D50 (mm)')
    p.add_argument('--cdp',    type=float, help='Critical Drawdown Pressure (psi)')
    p.add_argument('--sweep',  action='store_true', help='Print Qg sweep envelope')
    p.add_argument('--json',   action='store_true', help='Output raw JSON result')
    return p


def prompt_inputs() -> dict:
    print("\n=== Sand Production Predictor — Parameter Input ===\n")
    fields = [
        ('qg_mmscfd',          'Gas flow rate (MMscfd)',               5.0),
        ('bhfp_psi',           'Bottomhole flowing pressure (psi)',    1500.0),
        ('pi_psi',             'Reservoir pressure (psi)',             3500.0),
        ('water_cut_frac',     'Water cut (fraction 0–1)',             0.03),
        ('cumulative_prod_bscf','Cumulative production (Bscf)',        10.0),
        ('choke_size_64ths',   'Choke size (64ths of inch)',           48),
        ('ucs_psi',            'UCS (psi)',                            3000.0),
        ('porosity',           'Porosity (fraction)',                  0.22),
        ('permeability_md',    'Permeability (mD)',                    80.0),
        ('clay_content',       'Clay content (fraction)',              0.08),
        ('vsh',                'Shale volume Vsh (fraction)',          0.15),
        ('friction_angle_deg', 'Friction angle φ (degrees)',           28.0),
        ('cohesion_psi',       'Cohesion C (psi)',                     380.0),
        ('biot_coeff',         'Biot coefficient (0–1)',               0.78),
        ('grain_size_d50_mm',  'Median grain size D50 (mm)',           0.18),
        ('cdp_psi',            'Critical Drawdown Pressure (psi)',     500.0),
    ]
    inputs = {}
    for key, label, default in fields:
        raw = input(f"  {label} [{default}]: ").strip()
        val = float(raw) if raw else float(default)
        inputs[key] = val
    return inputs


def args_to_inputs(args) -> dict:
    mapping = {
        'qg_mmscfd': args.qg,
        'bhfp_psi': args.bhfp,
        'pi_psi': args.pi,
        'water_cut_frac': args.wc,
        'cumulative_prod_bscf': args.cum,
        'choke_size_64ths': args.choke,
        'ucs_psi': args.ucs,
        'porosity': args.poro,
        'permeability_md': args.perm,
        'clay_content': args.clay,
        'vsh': args.vsh,
        'friction_angle_deg': args.fric,
        'cohesion_psi': args.coh,
        'biot_coeff': args.biot,
        'grain_size_d50_mm': args.d50,
        'cdp_psi': args.cdp,
    }
    missing = [k for k, v in mapping.items() if v is None]
    if missing:
        print(f"Missing arguments: {missing}\nRun without arguments for interactive mode.")
        sys.exit(1)
    return {k: float(v) for k, v in mapping.items()}


def print_result(result: dict, inputs: dict):
    risk_icons = {'LOW': '✅', 'MODERATE': '⚠️ ', 'HIGH': '🔶', 'SEVERE': '🔴', 'CRITICAL': '🚨'}
    icon = risk_icons.get(result['risk_level'], '')

    print("\n" + "="*60)
    print("  SAND PRODUCTION PREDICTION RESULT")
    print("="*60)
    print(f"  INPUT  Qg = {inputs['qg_mmscfd']:.1f} MMscfd | "
          f"BHFP = {inputs['bhfp_psi']:.0f} psi | "
          f"Drawdown = {inputs['pi_psi']-inputs['bhfp_psi']:.0f} psi")
    print("-"*60)
    print(f"  Sand Onset Risk   : {icon} {result['risk_level']} "
          f"({result['onset_probability']*100:.1f}% probability)")
    print(f"  Predicted Sand    : {result['predicted_sand_rate_kg_day']:.3f} kg/day "
          f"({result['predicted_sand_rate_pptb']:.3f} pptb)")
    print(f"  Max Sand-Free Rate: {result['msfr_mmscfd']:.2f} MMscfd")
    print("-"*60)
    rec = result['recommendation']
    print("  RECOMMENDED ACTIONS:")
    for a in rec['actions'][:3]:
        print(f"    • {a}")
    if rec['mechanisms']:
        print("  MECHANISM FLAGS:")
        for m in rec['mechanisms']:
            print(f"    ↳ {m}")
    if result['alert']:
        print(f"\n  ⚠  ALERT: {result['alert']}")
    print("="*60)


def print_sweep(pipeline, inputs: dict):
    print(f"\nQg Sweep — Operating Envelope (Base well: BHFP={inputs['bhfp_psi']:.0f} psi)\n")
    qg_range = np.linspace(0.5, 15.0, 30)
    curve = pipeline.rate_vs_flow_curve(inputs, qg_range)
    print(f"{'Qg (MMscfd)':>12}  {'Onset Prob':>10}  {'Sand Rate (kg/d)':>16}  {'Risk':>8}")
    print("-" * 54)
    for _, row in curve.iterrows():
        pptb = row.sand_rate_kg_day * 0.622
        if pptb < 0.1:
            risk = "LOW"
        elif pptb < 1.0:
            risk = "MODERATE"
        elif pptb < 5.0:
            risk = "HIGH"
        elif pptb < 20:
            risk = "SEVERE"
        else:
            risk = "CRITICAL"
        print(f"{row.qg_mmscfd:>12.1f}  {row.onset_prob:>10.3f}  {row.sand_rate_kg_day:>16.3f}  {risk:>8}")


def main():
    _check_models()
    parser = build_parser()
    args = parser.parse_args()

    pipeline = SandProductionPipeline.load()

    # Determine inputs
    all_none = all(getattr(args, a) is None
                   for a in ['qg', 'bhfp', 'pi', 'wc', 'cum', 'choke',
                              'ucs', 'poro', 'perm', 'clay', 'vsh',
                              'fric', 'coh', 'biot', 'd50', 'cdp'])
    if all_none:
        inputs = prompt_inputs()
    else:
        inputs = args_to_inputs(args)

    result = pipeline.predict(inputs)

    if args.json:
        print(json.dumps(result, indent=2))
    else:
        print_result(result, inputs)
        if args.sweep:
            print_sweep(pipeline, inputs)


if __name__ == "__main__":
    main()
