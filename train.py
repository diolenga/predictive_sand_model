"""
Training entry point for the Sand Production Predictive Model.

DATA ACCUMULATION — how the model learns from everything, forever
-----------------------------------------------------------------
Every dataset you feed is merged into a single master file:
    data/MASTER_TRAINING_DATA.csv

When you run:
    python train.py --data real_data.csv    # adds real_data to master, retrains
    python train.py --data test_data.csv    # adds test_data on top, retrains
    python train.py --data validate.csv     # adds validate on top, retrains

The model is always retrained on ALL accumulated data — it never forgets.

Other flags:
    python train.py                 # retrain on existing master (no new data added)
    python train.py --regen         # replace synthetic portion, keep real data
    python train.py --reset         # CLEAR master, start fresh with new synthetic
    python train.py --no-append     # train on new file ONLY (don't update master)
    python train.py --no-shap       # skip SHAP plots (faster)
    python train.py --status        # show master dataset summary, no training
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

try:
    import shap
    _HAS_SHAP = True
except ImportError:
    _HAS_SHAP = False

try:
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    _HAS_MPL = True
except ImportError:
    _HAS_MPL = False

sys.path.append(str(Path(__file__).parent))
from src.features import engineer_features
from src.models import SandOnsetClassifier, SandRateRegressor
from src.pipeline import SandProductionPipeline

SYNTHETIC_PATH = Path("data/synthetic_timeseries.csv")
MASTER_PATH    = Path("data/MASTER_TRAINING_DATA.csv")
MODELS_DIR     = Path("models")

# Columns that define a unique row — used for deduplication when merging
_DEDUP_COLS = [
    'qg_mmscfd', 'bhfp_bar', 'pi_bar', 'water_cut_frac',
    'cumulative_prod_bscf', 'choke_size_64ths', 'ucs_bar', 'porosity',
    'permeability_md', 'clay_content', 'vsh', 'friction_angle_deg',
    'cohesion_bar', 'biot_coeff', 'grain_size_d50_mm', 'cdp_bar',
    'sand_onset', 'sand_rate_g_s',
]


# ── Data accumulation ─────────────────────────────────────────────────────────

def _tag_source(df: pd.DataFrame, label: str) -> pd.DataFrame:
    df = df.copy()
    df['_source'] = label
    return df


def merge_with_master(new_df: pd.DataFrame, source_label: str,
                      reset: bool = False) -> pd.DataFrame:
    """
    Permanently add new_df to the master dataset and return the combined result.

    - If reset=True: wipe the master first (real data is also cleared).
    - Deduplication is row-level on feature+target columns so the same file
      can be passed twice without inflating the dataset.
    """
    new_df = _tag_source(new_df, source_label)

    if reset or not MASTER_PATH.exists():
        combined = new_df
    else:
        master = pd.read_csv(MASTER_PATH)
        if '_source' not in master.columns:
            master['_source'] = 'unknown'

        combined = pd.concat([master, new_df], ignore_index=True)

        # Deduplicate: keep first occurrence of any identical feature row
        dedup_cols = [c for c in _DEDUP_COLS if c in combined.columns]
        n_before = len(combined)
        combined = combined.drop_duplicates(subset=dedup_cols, keep='first')
        n_dupes  = n_before - len(combined)
        if n_dupes:
            print(f"  ({n_dupes} duplicate rows removed)")

    MASTER_PATH.parent.mkdir(exist_ok=True)
    combined.to_csv(MASTER_PATH, index=False)
    return combined


def replace_synthetic_in_master(new_synthetic: pd.DataFrame) -> pd.DataFrame:
    """
    Replace rows from synthetic sources in master with a freshly generated batch,
    while preserving all real-data rows.  Called on --regen.
    """
    new_synthetic = _tag_source(new_synthetic, 'synthetic')

    if not MASTER_PATH.exists():
        combined = new_synthetic
    else:
        master = pd.read_csv(MASTER_PATH)
        if '_source' not in master.columns:
            master['_source'] = 'unknown'

        real_rows = master[~master['_source'].str.startswith('synthetic')]
        print(f"  Preserving {len(real_rows)} real-data rows; "
              f"replacing {len(master) - len(real_rows)} synthetic rows.")
        combined = pd.concat([real_rows, new_synthetic], ignore_index=True)

    combined.to_csv(MASTER_PATH, index=False)
    return combined


def print_data_summary(df: pd.DataFrame):
    """Print a provenance breakdown of the master dataset."""
    print(f"\n{'='*60}")
    print("  MASTER TRAINING DATASET")
    print(f"{'='*60}")
    print(f"  Total rows   : {len(df)}")
    print(f"  Sand onset   : {df['sand_onset'].mean()*100:.1f}%  "
          f"({int(df['sand_onset'].sum())} sanding rows)")
    print(f"  Sand rate    : {df['sand_rate_g_s'].min():.5f} – "
          f"{df['sand_rate_g_s'].max():.5f} g/s")

    if '_source' in df.columns:
        print("\n  Data sources:")
        for src, cnt in df['_source'].value_counts().items():
            pct = cnt / len(df) * 100
            bar = '█' * int(pct / 2)
            print(f"    {src:<40} {cnt:>5} rows  {pct:5.1f}%  {bar}")
    print(f"{'='*60}")


# ── Data loading ──────────────────────────────────────────────────────────────

def load_new_data(custom_path: str = None, regen: bool = False) -> pd.DataFrame:
    """Load a single data file (or generate synthetic). Does NOT touch the master."""
    if custom_path:
        path = Path(custom_path)
        print(f"\nLoading new data from: {path}")
        ext = path.suffix.lower()
        if ext in ('.xlsx', '.xls'):
            from data.load_excel import load_excel
            df = load_excel(str(path))
            print(f"  Excel auto-processed: {len(df)} rows")
            return df

        df = pd.read_csv(path)
        if 'sand_onset' in df.columns and 'sand_rate_g_s' in df.columns:
            print(f"  CSV loaded: {len(df)} rows")
            return df

        print("  Detected raw SCADA CSV — running through load_excel processor...")
        from data.load_excel import load_excel
        df = load_excel(str(path))
        print(f"  Auto-processed: {len(df)} rows")
        return df

    print("\nGenerating synthetic dataset...")
    from data.generate_data import generate
    return generate(save=regen)


# ── SHAP plots ────────────────────────────────────────────────────────────────

def plot_shap(model, df_feat: pd.DataFrame, layer_name: str, n_samples: int = 300):
    if not _HAS_SHAP or not _HAS_MPL:
        print("[SHAP] Skipped — install shap and matplotlib.")
        return
    sample = df_feat.sample(min(n_samples, len(df_feat)), random_state=42)
    X = sample[model.feature_cols].values
    X_scaled = model.scaler.transform(X)

    explainer   = shap.TreeExplainer(model.model)
    shap_values = explainer.shap_values(X_scaled)
    if isinstance(shap_values, list):
        shap_values = shap_values[1]

    fig, ax = plt.subplots(figsize=(10, 7))
    shap.summary_plot(shap_values, X_scaled, feature_names=model.feature_cols,
                      show=False, plot_size=None)
    plt.tight_layout()
    out = MODELS_DIR / f"{layer_name}_shap.png"
    plt.savefig(out, dpi=120, bbox_inches='tight')
    plt.close()
    print(f"SHAP plot saved → {out}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Train sand production predictive model",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--data',       type=str,  default=None,
                        help='New CSV or Excel file to add to master and retrain on')
    parser.add_argument('--regen',      action='store_true',
                        help='Regenerate synthetic data (replaces synthetic portion only)')
    parser.add_argument('--reset',      action='store_true',
                        help='CLEAR the master dataset and start fresh with new synthetic')
    parser.add_argument('--no-append',  action='store_true',
                        help='Train on --data file only, do NOT update master')
    parser.add_argument('--no-shap',    action='store_true',
                        help='Skip SHAP plots')
    parser.add_argument('--status',     action='store_true',
                        help='Show master dataset summary and exit (no training)')
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)

    # ── --status: just show what's in the master ──────────────────────────────
    if args.status:
        if MASTER_PATH.exists():
            df = pd.read_csv(MASTER_PATH)
            print_data_summary(df)
            print(f"\nMaster file: {MASTER_PATH.resolve()}")
        else:
            print("No master dataset yet. Run  python train.py  to create one.")
        return

    # ── Decide what training data to use ─────────────────────────────────────
    if args.no_append:
        # One-off: train on the supplied file only, don't touch master
        if not args.data and not args.regen:
            print("--no-append requires --data or --regen")
            sys.exit(1)
        df_raw = load_new_data(custom_path=args.data, regen=args.regen)
        print(f"\nTraining on {len(df_raw)} rows (--no-append: master NOT updated)")

    elif args.reset:
        # Wipe master, regenerate synthetic as new foundation
        print("\n[RESET] Clearing master dataset and starting fresh...")
        new_synthetic = load_new_data(regen=True)
        df_raw = replace_synthetic_in_master(new_synthetic)  # writes new master
        # If also given --data, fold that in too
        if args.data:
            extra = load_new_data(custom_path=args.data)
            source = Path(args.data).name
            df_raw = merge_with_master(extra, source_label=source)

    elif args.regen:
        # Replace only the synthetic rows — preserve all real data
        print("\n[REGEN] Regenerating synthetic data, preserving real rows...")
        new_synthetic = load_new_data(regen=True)
        df_raw = replace_synthetic_in_master(new_synthetic)
        if args.data:
            extra = load_new_data(custom_path=args.data)
            source = Path(args.data).name
            df_raw = merge_with_master(extra, source_label=source)

    elif args.data:
        # Normal use: add new file to master, retrain on everything
        new_df = load_new_data(custom_path=args.data)
        source = Path(args.data).name
        print(f"\nMerging '{source}' into master dataset...")
        df_raw = merge_with_master(new_df, source_label=source)

    else:
        # No new data: retrain on existing master (or generate if first run)
        if MASTER_PATH.exists():
            print(f"\nLoading existing master dataset from {MASTER_PATH}")
            df_raw = pd.read_csv(MASTER_PATH)
        else:
            print("\nNo master dataset found — generating synthetic data as foundation...")
            new_synthetic = load_new_data(regen=False)
            df_raw = merge_with_master(new_synthetic, source_label='synthetic')

    # ── Data provenance summary ───────────────────────────────────────────────
    print_data_summary(df_raw)

    # Drop internal tracking column before feature engineering
    df_raw_clean = df_raw.drop(columns=['_source'], errors='ignore')

    # ── Feature engineering ───────────────────────────────────────────────────
    print("\nEngineering features...")
    df = engineer_features(df_raw_clean)
    print(f"Feature matrix: {df.shape[0]} rows × {df.shape[1]} columns")

    # ── Layer 1 — Sand Onset Classifier ──────────────────────────────────────
    print("\n" + "="*60)
    print("LAYER 1 — Sand Onset Classifier")
    print("="*60)
    onset_model = SandOnsetClassifier()
    onset_model.fit(df, df['sand_onset'])
    onset_model.save()

    if not args.no_shap:
        try:
            plot_shap(onset_model, df, "layer1")
        except Exception as e:
            print(f"SHAP skipped: {e}")

    print("\nTop 10 features (Layer 1):")
    print(onset_model.feature_importances().head(10).to_string())

    # ── Layer 2 — Sand Rate Regressor ─────────────────────────────────────────
    print("\n" + "="*60)
    print("LAYER 2 — Sand Rate Regressor")
    print("="*60)
    rate_model = SandRateRegressor()
    rate_model.fit(df, df['sand_rate_g_s'])
    rate_model.save()

    if not args.no_shap:
        try:
            plot_shap(rate_model, df[df['sand_rate_g_s'] > 0.001], "layer2")
        except Exception as e:
            print(f"SHAP skipped: {e}")

    print("\nTop 10 features (Layer 2):")
    print(rate_model.feature_importances().head(10).to_string())

    # ── Sanity check ──────────────────────────────────────────────────────────
    print("\n" + "="*60)
    print("END-TO-END SANITY CHECK")
    print("="*60)
    pipeline = SandProductionPipeline(onset_model, rate_model)
    test_input = {
        'qg_mmscfd':            25.0,
        'bhfp_bar':             140.0,
        'pi_bar':               150.0,
        'water_cut_frac':       0.03,
        'cumulative_prod_bscf': 0.5,
        'choke_size_64ths':     48,
        'ucs_bar':              220.0,
        'porosity':             0.22,
        'permeability_md':      100.0,
        'clay_content':         0.08,
        'vsh':                  0.15,
        'friction_angle_deg':   28.0,
        'cohesion_bar':         24.0,
        'biot_coeff':           0.80,
        'grain_size_d50_mm':    0.18,
        'cdp_bar':              10.0,
    }
    result = pipeline.predict(test_input)
    print(f"INPUT:  Qg=25 MMscfd | BHFP=140 bar | Drawdown=10 bar")
    print(f"OUTPUT: {result['risk_level']}  "
          f"onset={result['onset_probability']*100:.1f}%  "
          f"rate={result['predicted_sand_rate_g_s']:.4f} g/s  "
          f"MSFR={result['msfr_mmscfd']:.2f} MMscfd")

    print(f"\nTraining complete. Models saved to models/")
    print(f"Master dataset: {len(df_raw)} rows in {MASTER_PATH}")
    print("\nTo add more data next time:")
    print("  python train.py --data path/to/more_data.csv")


if __name__ == "__main__":
    main()
