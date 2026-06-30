"""
CLI inference for the Sand Production Predictive Model.

Usage examples:

  # Interactive (prompts for each parameter)
  python predict.py

  # Pass parameters directly (pressures in bar)
  python predict.py --qg 25.0 --bhfp 140 --pi 150 --wc 0.03 \
      --cum 0.5 --choke 48 --ucs 220 --poro 0.22 --perm 100 \
      --clay 0.08 --vsh 0.15 --fric 28 --coh 24 --biot 0.80 \
      --d50 0.18 --cdp 10

  # Sweep Qg range and print operating envelope
  python predict.py --sweep --qg 25.0 --bhfp 140 --pi 150 ...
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
    p.add_argument('--bhfp',   type=float, help='Bottomhole flowing pressure (bar)')
    p.add_argument('--pi',     type=float, help='Current reservoir pressure (bar)')
    p.add_argument('--wc',     type=float, help='Water cut (fraction 0–1)')
    p.add_argument('--cum',    type=float, help='Cumulative production (Bscf)')
    p.add_argument('--choke',  type=int,   help='Choke size (64ths of inch, 16–64)')
    p.add_argument('--ucs',    type=float, help='UCS (bar)')
    p.add_argument('--poro',   type=float, help='Porosity (fraction)')
    p.add_argument('--perm',   type=float, help='Permeability (mD)')
    p.add_argument('--clay',   type=float, help='Clay content (fraction)')
    p.add_argument('--vsh',    type=float, help='Shale volume (fraction)')
    p.add_argument('--fric',   type=float, help='Friction angle (degrees)')
    p.add_argument('--coh',    type=float, help='Cohesion (bar)')
    p.add_argument('--biot',   type=float, help='Biot coefficient (0–1)')
    p.add_argument('--d50',    type=float, help='Median grain size D50 (mm)')
    p.add_argument('--cdp',    type=float, help='Critical Drawdown Pressure (bar)')
    p.add_argument('--sweep',  action='store_true', help='Print Qg sweep envelope')
    p.add_argument('--json',   action='store_true', help='Output raw JSON result')
    return p


def prompt_inputs() -> dict:
    print("\n=== Sand Production Predictor — Parameter Input ===\n")
    fields = [
        ('qg_mmscfd',          'Gas flow rate (MMscfd)',               25.0),
        ('bhfp_bar',           'Bottomhole flowing pressure (bar)',    140.0),
        ('pi_bar',             'Reservoir pressure (bar)',             150.0),
        ('water_cut_frac',     'Water cut (fraction 0–1)',             0.03),
        ('cumulative_prod_bscf','Cumulative production (Bscf)',        0.5),
        ('choke_size_64ths',   'Choke size (64ths of inch)',           48),
        ('ucs_bar',            'UCS (bar)',                            220.0),
        ('porosity',           'Porosity (fraction)',                  0.22),
        ('permeability_md',    'Permeability (mD)',                    100.0),
        ('clay_content',       'Clay content (fraction)',              0.08),
        ('vsh',                'Shale volume Vsh (fraction)',          0.15),
        ('friction_angle_deg', 'Friction angle φ (degrees)',           28.0),
        ('cohesion_bar',       'Cohesion C (bar)',                     24.0),
        ('biot_coeff',         'Biot coefficient (0–1)',               0.80),
        ('grain_size_d50_mm',  'Median grain size D50 (mm)',           0.18),
        ('cdp_bar',            'Critical Drawdown Pressure (bar)',     10.0),
    ]
    inputs = {}
    for key, label, default in fields:
        raw = input(f"  {label} [{default}]: ").strip()
        val = float(raw) if raw else float(default)
        inputs[key] = val
    return inputs


def args_to_inputs(args) -> dict:
    mapping = {
        'qg_mmscfd':          args.qg,
        'bhfp_bar':           args.bhfp,
        'pi_bar':             args.pi,
        'water_cut_frac':     args.wc,
        'cumulative_prod_bscf': args.cum,
        'choke_size_64ths':   args.choke,
        'ucs_bar':            args.ucs,
        'porosity':           args.poro,
        'permeability_md':    args.perm,
        'clay_content':       args.clay,
        'vsh':                args.vsh,
        'friction_angle_deg': args.fric,
        'cohesion_bar':       args.coh,
        'biot_coeff':         args.biot,
        'grain_size_d50_mm':  args.d50,
        'cdp_bar':            args.cdp,
    }
    missing = [k for k, v in mapping.items() if v is None]
    if missing:
        print(f"Missing arguments: {missing}\nRun without arguments for interactive mode.")
        sys.exit(1)
    return {k: float(v) for k, v in mapping.items()}


def print_result(result: dict, inputs: dict):
    risk_icons = {'LOW': '[OK]', 'MODERATE': '[!] ', 'HIGH': '[!!]', 'SEVERE': '[!!!]', 'CRITICAL': '[CRIT]'}
    icon = risk_icons.get(result['risk_level'], '')

    print("\n" + "="*60)
    print("  SAND PRODUCTION PREDICTION RESULT")
    print("="*60)
    print(f"  INPUT  Qg = {inputs['qg_mmscfd']:.1f} MMscfd | "
          f"BHFP = {inputs['bhfp_bar']:.1f} bar | "
          f"Drawdown = {inputs['pi_bar']-inputs['bhfp_bar']:.1f} bar")
    print("-"*60)
    print(f"  Sand Onset Risk   : {icon} {result['risk_level']} "
          f"({result['onset_probability']*100:.1f}% probability)")
    print(f"  Predicted Sand    : {result['predicted_sand_rate_g_s']:.4f} g/s")
    print(f"  Max Sand-Free Rate: {result['msfr_mmscfd']:.2f} MMscfd")
    print("-"*60)
    rec = result['recommendation']
    print("  RECOMMENDED ACTIONS:")
    for a in rec['actions'][:3]:
        print(f"    - {a}")
    if rec['mechanisms']:
        print("  MECHANISM FLAGS:")
        for m in rec['mechanisms']:
            print(f"    -> {m}")
    if result['alert']:
        print(f"\n  ALERT: {result['alert']}")
    print("="*60)


def print_sweep(pipeline, inputs: dict):
    print(f"\nQg Sweep — Operating Envelope (Base well: BHFP={inputs['bhfp_bar']:.1f} bar)\n")
    qg_range = np.linspace(0.5, 50.0, 30)
    curve = pipeline.rate_vs_flow_curve(inputs, qg_range)
    print(f"{'Qg (MMscfd)':>12}  {'Onset Prob':>10}  {'Sand Rate (g/s)':>15}  {'Risk':>8}")
    print("-" * 54)
    for _, row in curve.iterrows():
        rate = row.sand_rate_g_s
        if rate < 0.002:
            risk = "LOW"
        elif rate < 0.02:
            risk = "MODERATE"
        elif rate < 0.1:
            risk = "HIGH"
        elif rate < 0.4:
            risk = "SEVERE"
        else:
            risk = "CRITICAL"
        print(f"{row.qg_mmscfd:>12.1f}  {row.onset_prob:>10.3f}  {rate:>15.4f}  {risk:>8}")


def main():
    _check_models()
    parser = build_parser()
    args = parser.parse_args()

    pipeline = SandProductionPipeline.load()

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
