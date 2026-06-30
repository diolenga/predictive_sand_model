"""
Training entry point for the Sand Production Predictive Model.

Steps:
  1. Generate (or load) dataset
  2. Engineer features
  3. Train Layer 1 (onset classifier)
  4. Train Layer 2 (rate regressor, target: sand_rate_g_s)
  5. Save models to models/

Usage:
    python train.py                         # use cached synthetic dataset
    python train.py --regen                 # force re-generate synthetic data
    python train.py --data path/to/data.csv # use real data from CSV/Excel loader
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

DATA_PATH = Path("data/synthetic_timeseries.csv")
MODELS_DIR = Path("models")


def load_or_generate(regen: bool = False, custom_path: str = None) -> pd.DataFrame:
    if custom_path:
        print(f"Loading data from {custom_path}")
        ext = Path(custom_path).suffix.lower()

        # Excel file — run through the SCADA loader directly
        if ext in ('.xlsx', '.xls'):
            from data.load_excel import load_excel
            df = load_excel(custom_path)
            print(f"  (Excel auto-processed via load_excel: {len(df)} rows)")
            return df

        # CSV — check if it's a pre-processed model CSV or a raw SCADA export
        df = pd.read_csv(custom_path)
        if 'sand_onset' in df.columns and 'sand_rate_g_s' in df.columns:
            return df

        # Raw SCADA CSV (exported from Excel without pre-processing)
        print("  Detected raw SCADA CSV — running through load_excel processor...")
        from data.load_excel import load_excel
        df = load_excel(custom_path)
        print(f"  Auto-processed: {len(df)} rows ready for training")
        return df

    if regen or not DATA_PATH.exists():
        from data.generate_data import generate
        return generate(save=True)
    print(f"Loading cached dataset from {DATA_PATH}")
    return pd.read_csv(DATA_PATH)


def plot_shap(model, df_feat: pd.DataFrame, layer_name: str, n_samples: int = 300):
    """Save SHAP summary plot for feature importance (requires shap + matplotlib)."""
    if not _HAS_SHAP or not _HAS_MPL:
        print(f"[SHAP] Skipped — install shap and matplotlib for plots.")
        return
    sample = df_feat.sample(min(n_samples, len(df_feat)), random_state=42)
    X = sample[model.feature_cols].values
    X_scaled = model.scaler.transform(X)

    explainer = shap.TreeExplainer(model.model)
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
    print(f"SHAP plot saved -> {out}")


def main():
    parser = argparse.ArgumentParser(description="Train sand production predictive model")
    parser.add_argument('--regen', action='store_true', help='Regenerate synthetic data')
    parser.add_argument('--data', type=str, default=None, help='Path to real production CSV')
    parser.add_argument('--no-shap', action='store_true', help='Skip SHAP plots')
    args = parser.parse_args()

    MODELS_DIR.mkdir(exist_ok=True)

    # ------------------------------------------------------------------
    # 1. Load data
    # ------------------------------------------------------------------
    df_raw = load_or_generate(regen=args.regen, custom_path=args.data)
    print(f"\nRaw dataset: {df_raw.shape[0]} rows, {df_raw.shape[1]} columns")
    print(f"Sand onset prevalence: {df_raw['sand_onset'].mean()*100:.1f}%")

    # ------------------------------------------------------------------
    # 2. Feature engineering
    # ------------------------------------------------------------------
    print("\nEngineering features...")
    df = engineer_features(df_raw)
    print(f"Feature matrix: {df.shape}")

    # ------------------------------------------------------------------
    # 3. Layer 1 — Sand Onset Classifier
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("LAYER 1 — Sand Onset Classifier (XGBoost)")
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

    # ------------------------------------------------------------------
    # 4. Layer 2 — Sand Rate Regressor  (target: sand_rate_g_s)
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("LAYER 2 — Sand Rate Regressor (LightGBM)")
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

    # ------------------------------------------------------------------
    # 5. Quick end-to-end sanity check  (MB4-realistic inputs)
    # ------------------------------------------------------------------
    print("\n" + "="*60)
    print("END-TO-END SANITY CHECK")
    print("="*60)
    pipeline = SandProductionPipeline(onset_model, rate_model)

    # MB4 representative operating point: Pi=150 bar, BHP=140 bar → 10 bar drawdown > CDP (10 bar)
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
    print(f"\nINPUT:  Qg={test_input['qg_mmscfd']} MMscfd | "
          f"BHFP={test_input['bhfp_bar']} bar | "
          f"Drawdown={test_input['pi_bar']-test_input['bhfp_bar']} bar")
    print(f"\nOUTPUT:")
    print(f"  Sand Onset Risk:     {result['risk_level']} ({result['onset_probability']*100:.1f}% probability)")
    print(f"  Predicted Sand Rate: {result['predicted_sand_rate_g_s']:.4f} g/s")
    print(f"  Max Sand-Free Rate:  {result['msfr_mmscfd']:.2f} MMscfd")
    print(f"  Recommended Action:  {result['recommendation']['actions'][0]}")
    if result['recommendation']['mechanisms']:
        print(f"  Mechanism Flag:      {result['recommendation']['mechanisms'][0]}")
    if result['alert']:
        print(f"  Alert:               {result['alert']}")

    print("\nTraining complete. Models saved to models/")


if __name__ == "__main__":
    main()
