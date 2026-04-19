"""
Streamlit dashboard for the Sand Production Predictive Model.

Features:
  - Sidebar sliders for all well parameters
  - Real-time risk gauge, sand rate output, MSFR
  - Recommended actions and mechanisms
  - Operating envelope plot (sand rate vs Qg)
  - SHAP feature importance (if saved during training)

Run: streamlit run app.py
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import plotly.express as px
import streamlit as st

sys.path.append(str(Path(__file__).parent))

# ──────────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Sand Production Predictor",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ──────────────────────────────────────────────────────────────────────────────
# Model loading (cached)
# ──────────────────────────────────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading predictive models...")
def load_pipeline():
    from src.pipeline import SandProductionPipeline
    if not SandProductionPipeline.models_exist():
        st.info("No trained models found — training now (takes ~60 s)...")
        import subprocess
        result = subprocess.run(
            [sys.executable, "train.py", "--no-shap"],
            capture_output=True, text=True
        )
        if result.returncode != 0:
            st.error(f"Training failed:\n{result.stderr}")
            st.stop()
    return SandProductionPipeline.load()


# ──────────────────────────────────────────────────────────────────────────────
# Helpers
# ──────────────────────────────────────────────────────────────────────────────

RISK_COLORS = {
    'LOW': '#2ecc71',
    'MODERATE': '#f1c40f',
    'HIGH': '#e67e22',
    'SEVERE': '#e74c3c',
    'CRITICAL': '#8e44ad',
}

RISK_GAUGE_RANGES = [
    [0, 20,  '#2ecc71'],
    [20, 40, '#f1c40f'],
    [40, 60, '#e67e22'],
    [60, 80, '#e74c3c'],
    [80, 100,'#8e44ad'],
]


def risk_gauge(probability_pct: float, risk_level: str):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=probability_pct,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Sand Onset Risk<br><b>{risk_level}</b>",
               'font': {'size': 18}},
        number={'suffix': '%', 'font': {'size': 32}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': RISK_COLORS.get(risk_level, '#999')},
            'steps': [
                {'range': [r[0], r[1]], 'color': r[2] + '40'} for r in RISK_GAUGE_RANGES
            ],
            'threshold': {
                'line': {'color': 'black', 'width': 3},
                'thickness': 0.75,
                'value': probability_pct,
            },
        },
    ))
    fig.update_layout(height=260, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def envelope_plot(curve: pd.DataFrame, msfr: float, current_qg: float):
    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=curve['qg_mmscfd'], y=curve['sand_rate_kg_day'],
        mode='lines+markers', name='Sand Rate',
        line=dict(color='#e74c3c', width=2),
        marker=dict(size=5),
    ))

    fig.add_vline(x=msfr, line_dash='dash', line_color='#2ecc71',
                  annotation_text=f"MSFR {msfr:.1f} MMscfd",
                  annotation_position="top right")

    fig.add_vline(x=current_qg, line_dash='dot', line_color='#3498db',
                  annotation_text=f"Current {current_qg:.1f} MMscfd",
                  annotation_position="bottom right")

    fig.add_hrect(y0=0, y1=0.13, fillcolor="#2ecc71", opacity=0.08,
                  annotation_text="Low risk zone", annotation_position="top left")

    fig.update_layout(
        title="Operating Envelope — Sand Rate vs. Gas Rate",
        xaxis_title="Gas Rate (MMscfd)",
        yaxis_title="Predicted Sand Rate (kg/day)",
        height=380,
        margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.02, y=0.98),
    )
    return fig


def onset_prob_plot(curve: pd.DataFrame, msfr: float):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve['qg_mmscfd'], y=curve['onset_prob'] * 100,
        mode='lines', name='Onset Probability',
        line=dict(color='#8e44ad', width=2),
        fill='tozeroy', fillcolor='rgba(142,68,173,0.1)',
    ))
    fig.add_vline(x=msfr, line_dash='dash', line_color='#2ecc71')
    fig.add_hline(y=25, line_dash='dot', line_color='#f39c12',
                  annotation_text="25% threshold")
    fig.update_layout(
        title="Sand Onset Probability vs. Gas Rate",
        xaxis_title="Gas Rate (MMscfd)",
        yaxis_title="Onset Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=300,
        margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


# ──────────────────────────────────────────────────────────────────────────────
# Sidebar — input parameters
# ──────────────────────────────────────────────────────────────────────────────

def sidebar_inputs() -> dict:
    st.sidebar.title("⛽ Well Parameters")

    st.sidebar.markdown("### 🔵 Dynamic (Production)")
    qg = st.sidebar.slider("Gas Flow Rate, Qg (MMscfd)", 0.1, 20.0, 5.2, 0.1)
    pi = st.sidebar.slider("Reservoir Pressure, Pi (psi)", 500, 10000, 3500, 50)
    bhfp = st.sidebar.slider("BHFP (psi)", 100, int(pi) - 10, min(1450, int(pi) - 100), 50)
    wc = st.sidebar.slider("Water Cut (fraction)", 0.0, 0.40, 0.03, 0.01)
    cum = st.sidebar.slider("Cumulative Production (Bscf)", 0.0, 500.0, 12.5, 0.5)
    choke = st.sidebar.select_slider("Choke Size (64ths)", options=list(range(8, 65, 4)), value=48)

    st.sidebar.markdown("### 🟤 Static (Formation)")
    ucs = st.sidebar.slider("UCS (psi)", 500, 12000, 3200, 100)
    poro = st.sidebar.slider("Porosity (fraction)", 0.05, 0.40, 0.22, 0.01)
    perm = st.sidebar.slider("Permeability (mD)", 1, 1000, 85, 1)
    clay = st.sidebar.slider("Clay Content (fraction)", 0.0, 0.40, 0.08, 0.01)
    vsh = st.sidebar.slider("Shale Volume Vsh (fraction)", 0.0, 0.50, 0.15, 0.01)

    st.sidebar.markdown("### ⚙️ Geomechanical")
    fric = st.sidebar.slider("Friction Angle φ (°)", 15, 45, 28, 1)
    coh = st.sidebar.slider("Cohesion C (psi)", 50, 3000, 380, 10)
    biot = st.sidebar.slider("Biot Coefficient", 0.3, 1.0, 0.78, 0.01)
    d50 = st.sidebar.slider("Grain Size D50 (mm)", 0.02, 1.0, 0.18, 0.01)
    cdp = st.sidebar.slider("Critical Drawdown Pressure, CDP (psi)", 50, 3000, 520, 10)

    return {
        'qg_mmscfd': qg,
        'bhfp_psi': float(bhfp),
        'pi_psi': float(pi),
        'water_cut_frac': wc,
        'cumulative_prod_bscf': cum,
        'choke_size_64ths': int(choke),
        'ucs_psi': float(ucs),
        'porosity': poro,
        'permeability_md': float(perm),
        'clay_content': clay,
        'vsh': vsh,
        'friction_angle_deg': float(fric),
        'cohesion_psi': float(coh),
        'biot_coeff': biot,
        'grain_size_d50_mm': d50,
        'cdp_psi': float(cdp),
    }


# ──────────────────────────────────────────────────────────────────────────────
# Main layout
# ──────────────────────────────────────────────────────────────────────────────

def main():
    st.title("Sand Production Predictive Model")
    st.markdown(
        "Real-time sand onset and rate prediction for gas wells. "
        "Adjust well parameters in the sidebar."
    )

    pipeline = load_pipeline()
    inputs = sidebar_inputs()

    with st.spinner("Running prediction..."):
        result = pipeline.predict(inputs)
        curve = pipeline.rate_vs_flow_curve(inputs)

    risk = result['risk_level']
    color = RISK_COLORS.get(risk, '#999')

    # ── Top KPI row ──
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Sand Onset Probability", f"{result['onset_probability']*100:.1f}%",
                delta=None)
    col2.metric("Predicted Sand Rate", f"{result['predicted_sand_rate_kg_day']:.3f} kg/day",
                f"{result['predicted_sand_rate_pptb']:.3f} pptb")
    col3.metric("Max Sand-Free Rate (MSFR)", f"{result['msfr_mmscfd']:.2f} MMscfd",
                delta=f"{result['msfr_mmscfd'] - inputs['qg_mmscfd']:+.2f} vs current")
    drawdown = inputs['pi_psi'] - inputs['bhfp_psi']
    col4.metric("Current Drawdown", f"{drawdown:.0f} psi",
                delta=f"CDP = {inputs['cdp_psi']:.0f} psi",
                delta_color="inverse")

    # ── Alert banner ──
    if result['alert']:
        st.markdown(
            f"<div style='background:{color}22; border-left:5px solid {color}; "
            f"padding:12px; border-radius:4px; margin:8px 0;'>"
            f"<b>{risk}</b> — {result['alert']}</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Gauge + Recommendations ──
    col_g, col_r = st.columns([1, 2])

    with col_g:
        st.plotly_chart(
            risk_gauge(result['onset_probability'] * 100, risk),
            use_container_width=True,
        )

    with col_r:
        rec = result['recommendation']
        st.markdown(f"#### Recommended Actions — <span style='color:{color}'>{risk} RISK</span>",
                    unsafe_allow_html=True)
        for action in rec['actions']:
            st.markdown(f"• {action}")

        if rec['mechanisms']:
            st.markdown("**Sand Control Mechanisms:**")
            for m in rec['mechanisms']:
                st.markdown(f"↳ *{m}*")

        st.markdown(f"**Allowable Rate:** `{rec['allowable_qg_mmscfd']:.2f} MMscfd`")

    st.divider()

    # ── Operating envelope plots ──
    tab1, tab2 = st.tabs(["Sand Rate Envelope", "Onset Probability Envelope"])
    with tab1:
        st.plotly_chart(
            envelope_plot(curve, result['msfr_mmscfd'], inputs['qg_mmscfd']),
            use_container_width=True,
        )
    with tab2:
        st.plotly_chart(
            onset_prob_plot(curve, result['msfr_mmscfd']),
            use_container_width=True,
        )

    # ── SHAP feature importance (if available) ──
    shap_path_l1 = Path("models/layer1_shap.png")
    shap_path_l2 = Path("models/layer2_shap.png")

    if shap_path_l1.exists() or shap_path_l2.exists():
        st.divider()
        st.markdown("#### Feature Importance (SHAP)")
        c1, c2 = st.columns(2)
        if shap_path_l1.exists():
            with c1:
                st.image(str(shap_path_l1), caption="Layer 1 — Sand Onset Classifier",
                         use_container_width=True)
        if shap_path_l2.exists():
            with c2:
                st.image(str(shap_path_l2), caption="Layer 2 — Sand Rate Regressor",
                         use_container_width=True)

    # ── Raw JSON ──
    with st.expander("Raw prediction output (JSON)"):
        st.json(result)

    # ── About ──
    with st.expander("Model architecture"):
        st.markdown("""
| Layer | Model | Output |
|---|---|---|
| 1 — Sand Onset | XGBoost Classifier + Mohr-Coulomb geomechanics | Onset probability (0–1) |
| 2 — Sand Rate | LightGBM Regressor + drag-force features | Sand rate (kg/day) |
| 3 — Recommendation | Rule-based decision matrix | Risk level + actions |

**Key physics features:** Critical Drawdown Pressure (CDP), excess drawdown,
superficial gas velocity, Ergun drag force index, Mohr-Coulomb cohesion/friction.
        """)


if __name__ == "__main__":
    main()
