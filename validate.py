"""
Model validation script — test predictions against held-out data.

This is the correct way to validate: keep test data completely separate
from training data, then compare predicted vs actual values.

Usage examples:

  # Validate against a separate CSV that has the right columns
  python validate.py --data data/my_test_data.csv

  # Validate against a raw SCADA Excel file (auto-converted)
  python validate.py --data "C:/Users/DIOR/Downloads/TEST_DATA.xlsx"

  # Validate against real_data.csv (held-out last 20%)
  python validate.py --data data/real_data.csv --split 0.8

  # Show plots too
  python validate.py --data data/real_data.csv --plot

Output:
  - Onset classifier: Accuracy, Precision, Recall, F1, AUC-ROC
  - Sand rate regression: MAE, RMSE, R², MAPE
  - Per-row comparison table

Is this the right approach? YES — this is standard ML evaluation:
  • Never test on data that was used for training
  • Use chronological split for time-series data (not random)
  • Report multiple metrics (single number is not enough)
  • Low AUC or high MAE → collect more training data or adjust features
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.append(str(Path(__file__).parent))

from src.features import engineer_features
from src.pipeline import SandProductionPipeline


# ── Metrics ─────────────────────────────────────────────────────────────────

def classification_metrics(y_true, y_pred_prob, threshold=0.5):
    from sklearn.metrics import (
        classification_report, roc_auc_score, confusion_matrix
    )
    y_pred = (y_pred_prob >= threshold).astype(int)
    print("\n── Sand Onset Classifier ──────────────────────────────────────")
    try:
        auc = roc_auc_score(y_true, y_pred_prob)
        print(f"  AUC-ROC        : {auc:.4f}  (1.0 = perfect, 0.5 = random)")
    except Exception:
        print("  AUC-ROC        : N/A (need both classes in test set)")
    print(f"  Threshold used : {threshold:.2f}")
    print(classification_report(y_true, y_pred,
                                target_names=['No Sand', 'Sand'],
                                zero_division=0))
    cm = confusion_matrix(y_true, y_pred)
    print(f"  Confusion matrix:")
    print(f"    Predicted→  No Sand  Sand")
    print(f"    No Sand      {cm[0,0]:5d}  {cm[0,1]:4d}")
    print(f"    Sand         {cm[1,0]:5d}  {cm[1,1]:4d}")


def regression_metrics(y_true, y_pred):
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    mask = y_true > 0
    mae  = mean_absolute_error(y_true, y_pred)
    rmse = np.sqrt(mean_squared_error(y_true, y_pred))
    r2   = r2_score(y_true, y_pred)
    mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100 if mask.any() else float('nan')

    print("\n── Sand Rate Regressor (g/s) ──────────────────────────────────")
    print(f"  MAE            : {mae:.5f} g/s   (mean absolute error)")
    print(f"  RMSE           : {rmse:.5f} g/s  (penalises large errors more)")
    print(f"  R²             : {r2:.4f}        (1.0 = perfect fit)")
    print(f"  MAPE           : {mape:.1f}%      (on non-zero actuals only)")

    # Qualitative interpretation
    if r2 > 0.85:
        print("  → GOOD model fit")
    elif r2 > 0.60:
        print("  → MODERATE fit — consider adding more training data")
    else:
        print("  → POOR fit — model needs more diverse training data")


def show_sample_table(df_test, pred_onset, pred_rate, n=15):
    comp = pd.DataFrame({
        'actual_onset':  df_test['sand_onset'].values,
        'pred_onset':    pred_onset,
        'actual_rate':   df_test['sand_rate_g_s'].round(5),
        'pred_rate':     np.round(pred_rate, 5),
        'error_g_s':     np.round(np.abs(df_test['sand_rate_g_s'].values - pred_rate), 5),
    })
    onset_ok = (comp['actual_onset'] == comp['pred_onset']).sum()
    print(f"\n── Sample Comparison (first {n} rows) ─────────────────────────")
    print(comp.head(n).to_string(index=False))
    print(f"\n  Onset correct: {onset_ok}/{len(comp)} rows ({onset_ok/len(comp)*100:.0f}%)")


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Validate sand production model against held-out data",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument('--data',  required=True,
                        help='Path to test CSV or Excel file')
    parser.add_argument('--split', type=float, default=None,
                        help='If set (e.g. 0.8), use the LAST (1-split) fraction as test set. '
                             'Otherwise use the entire file as test data.')
    parser.add_argument('--threshold', type=float, default=0.5,
                        help='Onset probability threshold (default 0.5)')
    parser.add_argument('--plot', action='store_true',
                        help='Show matplotlib scatter / time-series plots')
    parser.add_argument('--add-to-training', action='store_true',
                        help='After validation, merge this data into the master training '
                             'dataset and retrain the model so it learns from it. '
                             'Use this once you are satisfied the data is clean and correct.')
    args = parser.parse_args()

    if not SandProductionPipeline.models_exist():
        print("No trained models found. Run `python train.py` first.")
        sys.exit(1)

    # ── Load test data ────────────────────────────────────────────────────────
    path = Path(args.data)
    print(f"\nLoading test data from: {path}")

    if path.suffix.lower() in ('.xlsx', '.xls'):
        from data.load_excel import load_excel
        df_raw = load_excel(str(path))
        print(f"  (Excel auto-converted via load_excel)")
    else:
        df_raw = pd.read_csv(path)
        if 'sand_onset' not in df_raw.columns or 'sand_rate_g_s' not in df_raw.columns:
            print("  Detected raw SCADA CSV — running through load_excel processor...")
            from data.load_excel import load_excel
            df_raw = load_excel(str(path))

    print(f"  Rows loaded     : {len(df_raw)}")
    print(f"  Sand onset days : {df_raw['sand_onset'].sum()} / {len(df_raw)} ({df_raw['sand_onset'].mean()*100:.1f}%)")
    print(f"  Sand rate range : {df_raw['sand_rate_g_s'].min():.5f} – {df_raw['sand_rate_g_s'].max():.5f} g/s")

    # ── Chronological split (if requested) ───────────────────────────────────
    if args.split is not None:
        if not (0.0 < args.split < 1.0):
            print("--split must be between 0 and 1 (e.g. 0.8 means first 80% = train)")
            sys.exit(1)
        cut = int(len(df_raw) * args.split)
        df_test = df_raw.iloc[cut:].reset_index(drop=True)
        print(f"\n  Using last {len(df_test)} rows as test set (chronological split at {args.split:.0%})")
        print(f"  NOTE: To retrain on only the first {cut} rows, run:")
        print(f"        python train.py --data {path}")
        print(f"        (then re-run this script)")
    else:
        df_test = df_raw
        print(f"\n  Using ALL {len(df_test)} rows as test set")
        print("  NOTE: If these rows were used for training, metrics will be optimistic.")

    if len(df_test) == 0:
        print("Test set is empty — increase --split or use a larger file.")
        sys.exit(1)

    # ── Feature engineering ───────────────────────────────────────────────────
    print("\nEngineering features...")
    df_feat = engineer_features(df_test)

    # ── Load pipeline and predict ─────────────────────────────────────────────
    print("Loading model and predicting...")
    pipeline = SandProductionPipeline.load()

    pred_onset_prob = pipeline.onset_model.predict_proba(df_feat)
    pred_rate_raw   = pipeline.rate_model.predict(df_feat)
    # Apply cascade gate (same as pipeline.predict)
    pred_rate       = pred_rate_raw * pred_onset_prob
    pred_onset      = (pred_onset_prob >= args.threshold).astype(int)

    # ── Metrics ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("  VALIDATION RESULTS")
    print(f"{'='*60}")
    print(f"  Test rows: {len(df_test)}")

    classification_metrics(df_test['sand_onset'].values, pred_onset_prob, args.threshold)
    regression_metrics(df_test['sand_rate_g_s'].values, pred_rate)
    show_sample_table(df_test, pred_onset, pred_rate)

    # ── Guidance ──────────────────────────────────────────────────────────────
    print(f"\n── Interpreting Results ───────────────────────────────────────")
    print("  AUC > 0.85  → onset classifier reliable for operational decisions")
    print("  AUC < 0.70  → need more diverse training data (different drawdown levels)")
    print("  R²  > 0.80  → rate prediction reliable for quantitative estimates")
    print("  R²  < 0.60  → rate prediction is directional only, not quantitative")
    print("  To improve: run  python train.py --data <more_data.csv>")

    # ── Optionally fold validated data into master training set ──────────────
    if args.add_to_training:
        print(f"\n── Adding to Master Training Dataset ─────────────────────────")
        try:
            import subprocess
            source_label = Path(args.data).name
            # Use the FULL file (not just test split) so no data is wasted
            result_proc = subprocess.run(
                [sys.executable, "train.py", "--data", args.data, "--no-shap"],
                capture_output=False
            )
            if result_proc.returncode == 0:
                print(f"  Data from '{source_label}' added to master and model retrained.")
                print("  Restart the Streamlit app to load the updated model.")
            else:
                print("  Training step failed — check output above.")
        except Exception as e:
            print(f"  Could not retrain: {e}")

    # ── Optional plots ────────────────────────────────────────────────────────
    if args.plot:
        try:
            import matplotlib.pyplot as plt

            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            # Scatter: predicted vs actual sand rate
            ax = axes[0]
            ax.scatter(df_test['sand_rate_g_s'], pred_rate,
                       alpha=0.5, s=20, c='steelblue')
            lim = max(df_test['sand_rate_g_s'].max(), pred_rate.max()) * 1.05
            ax.plot([0, lim], [0, lim], 'r--', linewidth=1, label='Perfect')
            ax.set_xlabel("Actual Sand Rate (g/s)")
            ax.set_ylabel("Predicted Sand Rate (g/s)")
            ax.set_title("Predicted vs Actual — Sand Rate")
            ax.legend()

            # Time-series: onset probability vs actual onset
            ax2 = axes[1]
            x = np.arange(len(df_test))
            ax2.bar(x, df_test['sand_onset'], color='lightcoral',
                    alpha=0.4, label='Actual Onset')
            ax2.plot(x, pred_onset_prob, color='steelblue',
                     linewidth=1.5, label='Predicted Probability')
            ax2.axhline(args.threshold, color='gray', linestyle='--',
                        linewidth=1, label=f'Threshold {args.threshold}')
            ax2.set_xlabel("Row (chronological)")
            ax2.set_ylabel("Sand Onset")
            ax2.set_title("Onset Probability vs Actual")
            ax2.legend()

            plt.tight_layout()
            plt.savefig("validation_plots.png", dpi=120, bbox_inches='tight')
            print("\n  Plots saved → validation_plots.png")
            plt.show()
        except ImportError:
            print("\n  (Install matplotlib to enable --plot)")


if __name__ == "__main__":
    main()
