"""
Streamlit dashboard for the Sand Production Predictive Model.

Run: python -m streamlit run app.py

Pressures in bar | Sand rate in g/s | Flow rate in MMscfd
"""

import sys
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

sys.path.append(str(Path(__file__).parent))

st.set_page_config(
    page_title="Sand Production Predictor",
    page_icon="⛽",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Model loading ────────────────────────────────────────────────────────────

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


# ── Constants ────────────────────────────────────────────────────────────────

RISK_COLORS = {
    'LOW':      '#2ecc71',
    'MODERATE': '#f1c40f',
    'HIGH':     '#e67e22',
    'SEVERE':   '#e74c3c',
    'CRITICAL': '#8e44ad',
}

COMPLETION_LABELS = {
    0: "Open Hole",
    1: "Slotted Liner",
    2: "Wire Wrap Screen",
    3: "Gravel Pack",
    4: "Frac Pack",
}

HORIZON_OPTIONS = {"1 Week": 7, "2 Weeks": 14, "1 Month": 30}


# ── Plot helpers ─────────────────────────────────────────────────────────────

def risk_gauge(probability_pct: float, risk_level: str):
    gauge_steps = [
        [0,  20,  '#2ecc71'],
        [20, 40,  '#f1c40f'],
        [40, 60,  '#e67e22'],
        [60, 80,  '#e74c3c'],
        [80, 100, '#8e44ad'],
    ]
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=probability_pct,
        domain={'x': [0, 1], 'y': [0, 1]},
        title={'text': f"Sand Onset Risk<br><b>{risk_level}</b>", 'font': {'size': 17}},
        number={'suffix': '%', 'font': {'size': 32}},
        gauge={
            'axis': {'range': [0, 100], 'tickwidth': 1},
            'bar': {'color': RISK_COLORS.get(risk_level, '#999')},
            'steps': [
                {'range': [r[0], r[1]],
                 'color': f'rgba({int(r[2][1:3],16)},{int(r[2][3:5],16)},{int(r[2][5:7],16)},0.20)'}
                for r in gauge_steps
            ],
            'threshold': {
                'line': {'color': 'black', 'width': 3},
                'thickness': 0.75,
                'value': probability_pct,
            },
        },
    ))
    fig.update_layout(height=250, margin=dict(l=10, r=10, t=50, b=10))
    return fig


def envelope_plot(curve: pd.DataFrame, msfr: float, current_qg: float):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve['qg_mmscfd'], y=curve['sand_rate_g_s'],
        mode='lines+markers', name='Sand Rate',
        line=dict(color='#e74c3c', width=2), marker=dict(size=5),
    ))
    fig.add_vline(x=msfr, line_dash='dash', line_color='#2ecc71',
                  annotation_text=f"MSFR {msfr:.1f} MMscfd",
                  annotation_position="top right")
    fig.add_vline(x=current_qg, line_dash='dot', line_color='#3498db',
                  annotation_text=f"Current {current_qg:.1f} MMscfd",
                  annotation_position="bottom right")
    fig.add_hrect(y0=0, y1=0.002, fillcolor="#2ecc71", opacity=0.08,
                  annotation_text="Low risk zone", annotation_position="top left")
    fig.update_layout(
        title="Operating Envelope — Sand Rate vs. Gas Rate",
        xaxis_title="Gas Rate (MMscfd)", yaxis_title="Predicted Sand Rate (g/s)",
        height=360, margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.02, y=0.98),
    )
    return fig


def onset_prob_plot(curve: pd.DataFrame, msfr: float):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=curve['qg_mmscfd'], y=curve['onset_prob'] * 100,
        mode='lines', name='Onset Probability',
        line=dict(color='#8e44ad', width=2),
        fill='tozeroy', fillcolor='rgba(142,68,173,0.10)',
    ))
    fig.add_vline(x=msfr, line_dash='dash', line_color='#2ecc71')
    fig.add_hline(y=25, line_dash='dot', line_color='#f39c12',
                  annotation_text="25% threshold")
    fig.update_layout(
        title="Sand Onset Probability vs. Gas Rate",
        xaxis_title="Gas Rate (MMscfd)", yaxis_title="Onset Probability (%)",
        yaxis=dict(range=[0, 100]),
        height=300, margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


def forecast_rate_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    for risk, color in RISK_COLORS.items():
        sub = fdf[fdf['risk_level'] == risk]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub['day'], y=sub['sand_rate_g_s'],
                mode='markers+lines', name=risk,
                line=dict(color=color, width=1.5),
                marker=dict(color=color, size=6),
            ))
    fig.update_layout(
        title="Daily Sand Rate Forecast",
        xaxis_title="Day", yaxis_title="Sand Rate (g/s)",
        height=300, margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def forecast_cumulative_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fdf['day'], y=fdf['cumulative_sand_kg'],
        mode='lines', name='Cumulative Sand',
        fill='tozeroy', fillcolor='rgba(231,76,60,0.12)',
        line=dict(color='#e74c3c', width=2),
    ))
    fig.update_layout(
        title="Cumulative Sand Production Forecast",
        xaxis_title="Day", yaxis_title="Cumulative Sand (kg)",
        height=270, margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


def forecast_pressure_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fdf['day'], y=fdf['pi_bar'],
        mode='lines', name='Reservoir Pressure',
        line=dict(color='#3498db', width=2),
    ))
    fig.add_trace(go.Scatter(
        x=fdf['day'], y=fdf['bhfp_bar'],
        mode='lines', name='BHFP',
        line=dict(color='#e67e22', width=2, dash='dash'),
    ))
    fig.update_layout(
        title="Pressure Decline Over Forecast Period",
        xaxis_title="Day", yaxis_title="Pressure (bar)",
        height=270, margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def forecast_gasrate_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=fdf['day'], y=fdf['qg_mmscfd'],
        mode='lines', name='Gas Rate',
        fill='tozeroy', fillcolor='rgba(52,152,219,0.10)',
        line=dict(color='#3498db', width=2),
    ))
    fig.update_layout(
        title="Gas Production Rate Forecast (Natural Decline)",
        xaxis_title="Day", yaxis_title="Gas Rate (MMscfd)",
        height=270, margin=dict(l=50, r=30, t=50, b=50),
    )
    return fig


# ── Sidebar inputs ───────────────────────────────────────────────────────────

def sidebar_inputs() -> dict:
    st.sidebar.title("Well Parameters")

    # ── Dynamic (Production) ──────────────────────────────────────────────────
    st.sidebar.markdown("### Dynamic (Production)")
    qg   = st.sidebar.slider("Gas Flow Rate, Qg (MMscfd)", 0.1, 60.0, 25.0, 0.5)
    pi   = st.sidebar.slider("Reservoir Pressure, Pi (bar)", 10, 700, 150, 5)
    # Default BHFP = Pi − 12 bar (drawdown > CDP=10 → active sanding regime,
    # matching real MB4 BHFP of ~135–142 bar against Pi=150 bar)
    bhfp_default = max(7, min(int(pi) - 12, int(pi) - 5))
    bhfp = st.sidebar.slider("BHFP (bar)", 7, int(pi) - 1, bhfp_default, 1)
    whfp = st.sidebar.slider("WHFP (bar)", 5, int(bhfp),
                              min(88, int(bhfp) - 5), 1)
    wc   = st.sidebar.slider("Water Cut (fraction)", 0.0, 0.40, 0.03, 0.01)
    cum  = st.sidebar.slider("Cumulative Production (Bscf)", 0.0, 500.0, 0.5, 0.5)
    choke = st.sidebar.select_slider("Choke Size (64ths)", options=list(range(8, 65, 4)), value=48)

    # ── Static (Formation) ───────────────────────────────────────────────────
    st.sidebar.markdown("### Static (Formation)")
    ucs  = st.sidebar.slider("UCS (bar)", 30, 800, 220, 10)
    poro = st.sidebar.slider("Porosity (fraction)", 0.05, 0.40, 0.22, 0.01)
    perm = st.sidebar.slider("Permeability (mD)", 1, 1000, 100, 1)
    clay = st.sidebar.slider("Clay Content (fraction)", 0.0, 0.40, 0.08, 0.01)
    vsh  = st.sidebar.slider("Shale Volume Vsh (fraction)", 0.0, 0.50, 0.15, 0.01)

    # ── Geomechanical ────────────────────────────────────────────────────────
    st.sidebar.markdown("### Geomechanical")
    fric = st.sidebar.slider("Friction Angle φ (°)", 15, 45, 28, 1)
    coh  = st.sidebar.slider("Cohesion C (bar)", 2, 200, 24, 2)
    biot = st.sidebar.slider("Biot Coefficient", 0.3, 1.0, 0.80, 0.01)
    d50  = st.sidebar.slider("Grain Size D50 (mm)", 0.02, 1.0, 0.18, 0.01)
    cdp  = st.sidebar.slider("Critical Drawdown Pressure CDP (bar)", 1, 150, 10, 1)

    # ── Well Completion ──────────────────────────────────────────────────────
    st.sidebar.markdown("### Well Completion")
    completion_label = st.sidebar.selectbox(
        "Completion Type",
        options=list(COMPLETION_LABELS.values()),
        index=0,
    )
    completion_type = {v: k for k, v in COMPLETION_LABELS.items()}[completion_label]

    n_perfs    = st.sidebar.slider("Perforations per Foot (spf)", 1, 8, 4, 1)
    perf_diam  = st.sidebar.slider("Perforation Diameter (inches)", 0.25, 0.75, 0.50, 0.05)

    # ── Sensor Data ──────────────────────────────────────────────────────────
    st.sidebar.markdown("### Sensor Data")
    acoustic = st.sidebar.number_input(
        "Acoustic Sand Reading (ppm; 0 = no sensor)", min_value=0.0,
        max_value=500.0, value=0.0, step=0.5,
        help="Real-time sand concentration from acoustic sensor (mg/m³ equivalent)"
    )

    # ── Advanced Parameters ──────────────────────────────────────────────────
    with st.sidebar.expander("Advanced Parameters"):
        temp_f  = st.slider("Reservoir Temperature (°F)", 100, 350, 160, 5)
        z_fact  = st.slider("Gas Z-Factor", 0.60, 1.10, 0.85, 0.01)
        ogip    = st.slider("OGIP (Bscf)", 10, 1500, 100, 10)

    temp_r = (temp_f + 459.67)  # convert °F → °R

    return {
        'qg_mmscfd':            qg,
        'bhfp_bar':             float(bhfp),
        'whfp_bar':             float(whfp),
        'pi_bar':               float(pi),
        'water_cut_frac':       wc,
        'cumulative_prod_bscf': cum,
        'choke_size_64ths':     int(choke),
        'ucs_bar':              float(ucs),
        'porosity':             poro,
        'permeability_md':      float(perm),
        'clay_content':         clay,
        'vsh':                  vsh,
        'friction_angle_deg':   float(fric),
        'cohesion_bar':         float(coh),
        'biot_coeff':           biot,
        'grain_size_d50_mm':    d50,
        'cdp_bar':              float(cdp),
        'completion_type':      int(completion_type),
        'n_perfs':              float(n_perfs),
        'perf_diam_in':         float(perf_diam),
        'acoustic_sand_ppm':    float(acoustic),
        'temp_r':               float(temp_r),
        'z_factor':             float(z_fact),
        'ogip_bscf':            float(ogip),
    }


# ── Main layout ──────────────────────────────────────────────────────────────

def main():
    st.title("Sand Production Predictive Model — MB#4")
    st.markdown(
        "Real-time sand onset prediction, rate quantification, and operational "
        "recommendations for gas wells. Adjust parameters in the sidebar."
    )

    pipeline = load_pipeline()

    if not hasattr(pipeline, 'predict_horizon'):
        st.cache_resource.clear()
        st.rerun()

    inputs = sidebar_inputs()

    with st.spinner("Running prediction..."):
        result = pipeline.predict(inputs)
        curve  = pipeline.rate_vs_flow_curve(inputs)

    risk  = result['risk_level']
    color = RISK_COLORS.get(risk, '#999')

    # ── KPI row ──────────────────────────────────────────────────────────────
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Sand Onset Probability", f"{result['onset_probability']*100:.1f}%")
    c2.metric("Predicted Sand Rate", f"{result['predicted_sand_rate_g_s']:.4f} g/s")
    c3.metric("Max Sand-Free Rate (MSFR)",
              f"{result['msfr_mmscfd']:.2f} MMscfd",
              f"{result['msfr_mmscfd'] - inputs['qg_mmscfd']:+.2f} vs current")
    drawdown = inputs['pi_bar'] - inputs['bhfp_bar']
    c4.metric("Current Drawdown",
              f"{drawdown:.1f} bar",
              f"CDP = {inputs['cdp_bar']:.1f} bar",
              delta_color="inverse")

    if result['alert']:
        st.markdown(
            f"<div style='background:{color}22; border-left:5px solid {color}; "
            f"padding:12px; border-radius:4px; margin:8px 0;'>"
            f"<b>{risk}</b> — {result['alert']}</div>",
            unsafe_allow_html=True,
        )

    st.divider()

    # ── Gauge + Recommendations ───────────────────────────────────────────────
    col_g, col_r = st.columns([1, 2])
    with col_g:
        st.plotly_chart(
            risk_gauge(result['onset_probability'] * 100, risk),
            use_container_width=True,
        )
    with col_r:
        rec = result['recommendation']
        st.markdown(
            f"#### Recommended Actions — <span style='color:{color}'>{risk} RISK</span>",
            unsafe_allow_html=True,
        )
        for action in rec['actions']:
            st.markdown(f"• {action}")
        if rec['mechanisms']:
            st.markdown("**Sand Control Mechanisms:**")
            for m in rec['mechanisms']:
                st.markdown(f"↳ *{m}*")
        st.markdown(f"**Allowable Rate:** `{rec['allowable_qg_mmscfd']:.2f} MMscfd`")

    st.divider()

    # ── Forecast horizon selector ─────────────────────────────────────────────
    st.markdown("#### Sand Production Forecast")
    hcol1, hcol2 = st.columns([3, 1])
    with hcol1:
        horizon_choice = st.radio(
            "Forecast Horizon", list(HORIZON_OPTIONS.keys()) + ["Custom"],
            horizontal=True, label_visibility="collapsed",
        )
    with hcol2:
        if horizon_choice == "Custom":
            horizon_days = st.number_input("Days", min_value=1, max_value=365, value=30)
        else:
            horizon_days = HORIZON_OPTIONS[horizon_choice]
            st.markdown(f"**{horizon_days} days**")

    with st.spinner(f"Computing {horizon_days}-day forecast..."):
        forecast_df = pipeline.predict_horizon(inputs, horizon_days=int(horizon_days))

    # Forecast summary metrics
    total_sand   = forecast_df['cumulative_sand_kg'].iloc[-1]
    peak_rate    = forecast_df['sand_rate_g_s'].max()
    risk_counts  = forecast_df['risk_level'].value_counts()
    days_high_up = int(risk_counts.get('HIGH', 0) + risk_counts.get('SEVERE', 0)
                       + risk_counts.get('CRITICAL', 0))

    fm1, fm2, fm3, fm4 = st.columns(4)
    fm1.metric("Total Sand (forecast)", f"{total_sand:.2f} kg",
               f"{total_sand * 2.205:.2f} lb")
    fm2.metric("Peak Sand Rate", f"{peak_rate:.4f} g/s")
    fm3.metric("Days at HIGH+ Risk", f"{days_high_up} / {horizon_days}")
    fm4.metric("Final Reservoir Pressure",
               f"{forecast_df['pi_bar'].iloc[-1]:.1f} bar",
               f"{forecast_df['pi_bar'].iloc[-1] - inputs['pi_bar']:+.1f} bar")

    # Forecast plots
    ftab1, ftab2, ftab3, ftab4 = st.tabs(["Daily Sand Rate", "Cumulative Sand", "Pressure Decline", "Gas Rate Decline"])
    with ftab1:
        st.plotly_chart(forecast_rate_plot(forecast_df), use_container_width=True)
    with ftab2:
        st.plotly_chart(forecast_cumulative_plot(forecast_df), use_container_width=True)
    with ftab3:
        st.plotly_chart(forecast_pressure_plot(forecast_df), use_container_width=True)
    with ftab4:
        st.plotly_chart(forecast_gasrate_plot(forecast_df), use_container_width=True)

    with st.expander("Forecast data table"):
        st.dataframe(
            forecast_df.rename(columns={
                'day': 'Day', 'qg_mmscfd': 'Qg (MMscfd)',
                'pi_bar': 'Pi (bar)', 'bhfp_bar': 'BHFP (bar)',
                'drawdown_bar': 'Drawdown (bar)',
                'onset_probability': 'Onset Prob',
                'sand_rate_g_s': 'Sand Rate (g/s)',
                'cumulative_sand_kg': 'Cumul. Sand (kg)',
                'risk_level': 'Risk',
            }),
            use_container_width=True, hide_index=True,
        )

    st.divider()

    # ── Operating envelope plots ──────────────────────────────────────────────
    st.markdown("#### Operating Envelope")
    etab1, etab2 = st.tabs(["Sand Rate vs. Qg", "Onset Probability vs. Qg"])
    with etab1:
        st.plotly_chart(
            envelope_plot(curve, result['msfr_mmscfd'], inputs['qg_mmscfd']),
            use_container_width=True,
        )
    with etab2:
        st.plotly_chart(
            onset_prob_plot(curve, result['msfr_mmscfd']),
            use_container_width=True,
        )

    # ── SHAP feature importance ───────────────────────────────────────────────
    shap_l1 = Path("models/layer1_shap.png")
    shap_l2 = Path("models/layer2_shap.png")
    if shap_l1.exists() or shap_l2.exists():
        st.divider()
        st.markdown("#### Feature Importance (SHAP)")
        c1, c2 = st.columns(2)
        if shap_l1.exists():
            with c1:
                st.image(str(shap_l1), caption="Layer 1 — Sand Onset Classifier",
                         use_container_width=True)
        if shap_l2.exists():
            with c2:
                st.image(str(shap_l2), caption="Layer 2 — Sand Rate Regressor",
                         use_container_width=True)

    # ── Raw JSON ──────────────────────────────────────────────────────────────
    with st.expander("Raw prediction output (JSON)"):
        st.json(result)

    # ── Model architecture ────────────────────────────────────────────────────
    with st.expander("Model architecture"):
        st.markdown("""
| Layer | Model | Output |
|---|---|---|
| 1 — Sand Onset | XGBoost Classifier + Mohr-Coulomb geomechanics | Onset probability (0–1) |
| 2 — Sand Rate | LightGBM Regressor + drag-force features | Sand rate (g/s) |
| 3 — Recommendation | Rule-based decision matrix | Risk level + actions |

**Units:** Pressure in bar | Sand rate in g/s | Flow rate in MMscfd

**Forecast:** Material-balance depletion model projects reservoir pressure, water cut,
and sand rate over user-selected horizon (1 week / 2 weeks / 1 month / custom).
        """)


if __name__ == "__main__":
    main()
