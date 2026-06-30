"""
Excel data loader for MB#4 sand production training data.

Converts SCADA Excel exports to the CSV format expected by train.py.

USAGE — from terminal:
    python data/load_excel.py --input "C:/Users/DIOR/Downloads/TRAINING DATA.xlsx"
    python train.py --data data/real_data.csv

HOW TO USE IN VS CODE (quick workflow):
    1. Drop your Excel file anywhere (e.g. data/ folder or Downloads)
    2. Right-click the file in the Explorer panel → "Copy Path"
    3. Run in terminal:
           python data/load_excel.py --input "<paste path here>"
    4. Then train:
           python train.py --data data/real_data.csv

EXPECTED EXCEL FORMAT (MB4 SCADA export):
    - One sheet called "training data" (or any name)
    - Header row containing: DAY | Flow rate(SCF/D) | BHP(Bar) | WHP(Bar) |
                             P initial | DRAWDOWN PRESSURE(Bar) |
                             sand rate(g/s) | cumulative sand(kg)
    - Data rows immediately below the header

OUTPUT COLUMNS in real_data.csv:
    well_id, time_step, qg_mmscfd, bhfp_bar, whfp_bar, pi_bar,
    drawdown_bar, water_cut_frac, choke_size_64ths, cumulative_prod_bscf,
    ucs_bar, porosity, permeability_md, clay_content, vsh,
    friction_angle_deg, cohesion_bar, biot_coeff, grain_size_d50_mm,
    cdp_bar, temp_r, z_factor, n_perfs, perf_diam_in, ogip_bscf,
    completion_type, acoustic_sand_ppm,
    sand_onset (target: 0/1), sand_rate_g_s (target)
"""

import argparse
import sys
from pathlib import Path
import numpy as np
import pandas as pd

# ---------------------------------------------------------------------------
# MB4 well static defaults
# Update these with actual lab / log data if you have them.
# ---------------------------------------------------------------------------
MB4_DEFAULTS = {
    'well_id':             'MB4',
    'ucs_bar':             220.0,   # ≈ 3190 psi — moderate consolidated sandstone
    'porosity':            0.22,
    'permeability_md':     100.0,
    'clay_content':        0.08,
    'vsh':                 0.15,
    'friction_angle_deg':  28.0,
    'cohesion_bar':        24.0,    # ≈ 348 psi
    'biot_coeff':          0.80,
    'grain_size_d50_mm':   0.18,
    'cdp_bar':             10.0,    # estimated from drawdown at sand onset
    'water_cut_frac':      0.03,
    'temp_r':              620.0,   # ≈ 160 °F reservoir temperature
    'z_factor':            0.85,
    'ogip_bscf':           500.0,
    'n_perfs':             4.0,
    'perf_diam_in':        0.5,
    'completion_type':     0,       # 0 = Open Hole (update if known)
    'acoustic_sand_ppm':   0.0,
}

# Sand rate threshold (g/s) for labelling sand_onset = 1
SAND_ONSET_THRESHOLD_GS = 0.01   # 0.01 g/s ≈ 0.864 kg/day


# ---------------------------------------------------------------------------
# Loader
# ---------------------------------------------------------------------------

def load_excel(excel_path: str) -> pd.DataFrame:
    """
    Load MB#4 TRAINING DATA Excel and return a cleaned training DataFrame.

    Handles:
      - Finding the header row automatically (looks for 'DAY' in column A)
      - Mapping Excel columns to model column names
      - Converting Flow rate from SCF/D to MMscfd
      - Deriving daily sand rate from the cumulative sand column
      - Computing cumulative gas production from daily flow rates
      - Estimating choke size from flow rate (linear proxy)
      - Filling all required static well properties from MB4_DEFAULTS
    """
    path = Path(excel_path)
    if path.suffix.lower() in ('.csv',):
        raw = pd.read_csv(excel_path, header=None)
    else:
        raw = pd.read_excel(excel_path, header=None)

    # Find header row (first row that contains 'DAY' in any column)
    header_row = None
    for i, row in raw.iterrows():
        for val in row:
            if str(val).strip().upper() == 'DAY':
                header_row = i
                break
        if header_row is not None:
            break

    if header_row is None:
        raise ValueError(
            "Could not find a header row starting with 'DAY' in the Excel file.\n"
            "Expected format: DAY | Flow rate(SCF/D) | BHP(Bar) | WHP(Bar) | ..."
        )

    if path.suffix.lower() in ('.csv',):
        df = pd.read_csv(excel_path, header=header_row, thousands=',')
    else:
        df = pd.read_excel(excel_path, header=header_row)
    df = df.dropna(how='all').reset_index(drop=True)

    # Drop columns that are entirely NaN (empty leading columns in Excel)
    df = df.dropna(axis=1, how='all')

    # Strip whitespace from column names
    df.columns = [str(c).strip() for c in df.columns]

    # ── Column mapping ────────────────────────────────────────────────────────
    col_map = {
        'DAY':                    'time_step',
        'Flow rate(SCF/D)':       'qg_scfd',
        'BHP(Bar)':               'bhfp_bar',
        'WHP(Bar)':               'whfp_bar',
        'P initial':              'pi_bar',
        'DRAWDOWN PRESSURE(Bar)': '_drawdown_excel',   # verify against computed
        'sand rate(g/s)':         '_sand_cumul_kg',    # actually cumulative kg (mislabeled)
        'cumulative sand(kg)':    '_cumul_kg_alt',
    }
    df = df.rename(columns={k: v for k, v in col_map.items() if k in df.columns})

    # Ensure numeric (some Excel exports have stray text)
    for col in df.columns:
        df[col] = pd.to_numeric(df[col], errors='coerce')
    df = df.dropna(subset=['time_step', 'qg_scfd', 'bhfp_bar']).reset_index(drop=True)

    # ── Unit conversions ──────────────────────────────────────────────────────
    # Flow rate: SCF/D → MMscfd
    df['qg_mmscfd'] = (df['qg_scfd'] / 1_000_000.0).round(4)

    # time_step: 0-indexed day number
    df['time_step'] = df['time_step'].astype(int) - 1

    # ── Derive daily sand rate in g/s ─────────────────────────────────────────
    # Column "_sand_cumul_kg" is a running cumulative total in kg (despite "g/s" label).
    # Diff gives daily production in kg/day; divide by 86.4 to get g/s.
    cumul = df['_sand_cumul_kg']
    daily_kg = cumul.diff().fillna(cumul.iloc[0]).clip(lower=0.0)  # kg/day
    df['sand_rate_g_s'] = (daily_kg / 86.4).round(6)

    # Sand onset label
    df['sand_onset'] = (df['sand_rate_g_s'] > SAND_ONSET_THRESHOLD_GS).astype(int)

    # Recalculate drawdown from pressure columns (more reliable than Excel column)
    df['drawdown_bar'] = (df['pi_bar'] - df['bhfp_bar']).round(3)

    # ── Derived production columns ────────────────────────────────────────────
    # Cumulative gas: MMscfd × 1 day = MMscf; 1000 MMscf = 1 Bscf
    df['cumulative_prod_bscf'] = (df['qg_mmscfd'] * 0.001).cumsum().round(6)

    # Estimate choke size proportional to flow rate (proxy — update if you have actuals)
    qg_max = df['qg_mmscfd'].max()
    df['choke_size_64ths'] = (
        8 + (df['qg_mmscfd'] / max(qg_max, 1.0)) * 56
    ).clip(8, 64).round(0).astype(int)

    # ── Add static well properties ────────────────────────────────────────────
    for col, val in MB4_DEFAULTS.items():
        if col not in df.columns:
            df[col] = val

    # ── Clean up internal columns ─────────────────────────────────────────────
    drop_cols = ['qg_scfd', '_drawdown_excel', '_sand_cumul_kg', '_cumul_kg_alt']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    return df


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="Convert MB#4 SCADA Excel to training CSV for sand production model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--input', '-i', required=True,
                        help='Path to Excel file (e.g. "C:/Users/DIOR/Downloads/TRAINING DATA.xlsx")')
    parser.add_argument('--output', '-o', default='data/real_data.csv',
                        help='Output CSV path (default: data/real_data.csv)')
    args = parser.parse_args()

    print(f"\nLoading Excel: {args.input}")
    df = load_excel(args.input)

    print(f"Rows loaded       : {len(df)}")
    print(f"Sand onset days   : {df['sand_onset'].sum()} / {len(df)} ({df['sand_onset'].mean()*100:.1f}%)")
    print(f"Sand rate (g/s)   : min={df['sand_rate_g_s'].min():.5f}  "
          f"max={df['sand_rate_g_s'].max():.5f}  mean={df['sand_rate_g_s'].mean():.5f}")
    print(f"Flow rate (MMscfd): min={df['qg_mmscfd'].min():.2f}  "
          f"max={df['qg_mmscfd'].max():.2f}  mean={df['qg_mmscfd'].mean():.2f}")
    print(f"BHP range (bar)   : {df['bhfp_bar'].min():.1f} – {df['bhfp_bar'].max():.1f}")
    print(f"Pi (bar)          : {df['pi_bar'].iloc[0]:.1f} (constant)")

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index=False)
    print(f"\nSaved -> {out_path}")
    print(f"\nNext step - train the model:")
    print(f"  python train.py --data {args.output}")


if __name__ == '__main__':
    main()
