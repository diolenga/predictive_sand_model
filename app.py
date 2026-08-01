"""
Streamlit dashboard for the Sand Production Predictive Model.

Run: python -m streamlit run app.py

Pressures in bar | Sand rate in g/s | Flow rate in MMscfd
"""

import io
import sys
from datetime import timedelta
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


def drawdown_vs_sandrate_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    for risk, color in RISK_COLORS.items():
        sub = fdf[fdf['risk_level'] == risk]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub['drawdown_bar'], y=sub['sand_rate_g_s'],
                mode='markers', name=risk,
                marker=dict(color=color, size=9, opacity=0.85,
                            line=dict(color='white', width=1)),
                text=[f"Day {d}" for d in sub['day']],
                hovertemplate="Drawdown: %{x:.2f} bar<br>Sand Rate: %{y:.5f} g/s<br>%{text}<extra></extra>",
            ))
    fig.update_layout(
        title="Drawdown Pressure vs. Sand Rate",
        xaxis_title="Drawdown (bar)", yaxis_title="Sand Rate (g/s)",
        height=360, margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def sandrate_vs_gasrate_plot(fdf: pd.DataFrame):
    fig = go.Figure()
    for risk, color in RISK_COLORS.items():
        sub = fdf[fdf['risk_level'] == risk]
        if len(sub):
            fig.add_trace(go.Scatter(
                x=sub['qg_mmscfd'], y=sub['sand_rate_g_s'],
                mode='markers', name=risk,
                marker=dict(color=color, size=9, opacity=0.85,
                            line=dict(color='white', width=1)),
                text=[f"Day {d}" for d in sub['day']],
                hovertemplate="Qg: %{x:.2f} MMscfd<br>Sand Rate: %{y:.5f} g/s<br>%{text}<extra></extra>",
            ))
    fig.update_layout(
        title="Sand Rate vs. Gas Rate (Forecast Period)",
        xaxis_title="Gas Rate (MMscfd)", yaxis_title="Sand Rate (g/s)",
        height=360, margin=dict(l=50, r=30, t=50, b=50),
        legend=dict(x=0.01, y=0.99),
    )
    return fig


def generate_excel_report(forecast_df: pd.DataFrame, curve: pd.DataFrame,
                           inputs: dict, result: dict,
                           day_start: int, day_end: int,
                           start_date: pd.Timestamp,
                           pipeline=None) -> io.BytesIO:
    """Build a multi-sheet Excel report with charts and recommendations."""
    try:
        import xlsxwriter
    except ImportError:
        raise ImportError("xlsxwriter is required — run: pip install xlsxwriter")

    # Filter forecast to selected day range
    fdf = forecast_df[
        (forecast_df['day'] >= day_start) & (forecast_df['day'] <= day_end)
    ].copy().reset_index(drop=True)
    fdf['date'] = [start_date + timedelta(days=int(d)) for d in fdf['day']]

    buf = io.BytesIO()
    wb = xlsxwriter.Workbook(buf)

    # ── Formats ──────────────────────────────────────────────────────────────
    title_fmt   = wb.add_format({'bold': True, 'font_size': 14, 'font_color': '#1a5276'})
    section_fmt = wb.add_format({'bold': True, 'font_size': 11, 'font_color': '#2c3e50',
                                 'bottom': 1, 'bottom_color': '#2c3e50'})
    key_fmt     = wb.add_format({'bold': True, 'font_color': '#34495e'})
    val_fmt     = wb.add_format({'border': 1, 'border_color': '#bdc3c7'})
    header_fmt  = wb.add_format({'bold': True, 'bg_color': '#2c3e50', 'font_color': 'white',
                                 'border': 1, 'align': 'center'})
    num_fmt     = wb.add_format({'num_format': '0.00000', 'border': 1, 'border_color': '#ecf0f1'})
    int_fmt     = wb.add_format({'num_format': '0', 'border': 1, 'border_color': '#ecf0f1'})
    date_fmt    = wb.add_format({'num_format': 'yyyy-mm-dd', 'border': 1, 'border_color': '#ecf0f1'})
    risk_fmts   = {
        'LOW':      wb.add_format({'bold': True, 'bg_color': '#d5f5e3', 'font_color': '#1e8449', 'border': 1}),
        'MODERATE': wb.add_format({'bold': True, 'bg_color': '#fef9e7', 'font_color': '#b7950b', 'border': 1}),
        'HIGH':     wb.add_format({'bold': True, 'bg_color': '#fde8d8', 'font_color': '#ca6f1e', 'border': 1}),
        'SEVERE':   wb.add_format({'bold': True, 'bg_color': '#fadbd8', 'font_color': '#a93226', 'border': 1}),
        'CRITICAL': wb.add_format({'bold': True, 'bg_color': '#f4ecf7', 'font_color': '#7d3c98', 'border': 1}),
    }

    # ── Sheet 1: Summary ─────────────────────────────────────────────────────
    ws1 = wb.add_worksheet('Summary')
    ws1.set_column('A:A', 32)
    ws1.set_column('B:B', 28)

    r = 0
    ws1.write(r, 0, 'MB#4 Sand Production Forecast Report', title_fmt)
    r += 1
    ws1.write(r, 0, f'Generated: {pd.Timestamp.now().strftime("%Y-%m-%d %H:%M")}')
    r += 1
    ws1.write(r, 0,
              f'Report Period: Day {day_start} – Day {day_end}  '
              f'({(start_date + timedelta(days=day_start)).strftime("%Y-%m-%d")} → '
              f'{(start_date + timedelta(days=day_end)).strftime("%Y-%m-%d")})')
    r += 2

    def _section(label):
        nonlocal r
        ws1.write(r, 0, label, section_fmt)
        ws1.write(r, 1, '', section_fmt)
        r += 1

    def _row(k, v, vfmt=None):
        nonlocal r
        ws1.write(r, 0, k, key_fmt)
        ws1.write(r, 1, v, vfmt or val_fmt)
        r += 1

    # Current prediction
    risk = result['risk_level']
    _section('CURRENT PREDICTION')
    _row('Sand Onset Probability', f"{result['onset_probability']*100:.1f}%")
    _row('Predicted Sand Rate', f"{result['predicted_sand_rate_g_s']:.5f} g/s")
    _row('Max Sand-Free Rate (MSFR)', f"{result['msfr_mmscfd']:.2f} MMscfd")
    _row('Risk Level', risk, risk_fmts.get(risk, val_fmt))
    _row('Current Drawdown', f"{inputs['pi_bar'] - inputs['bhfp_bar']:.1f} bar")
    r += 1

    # Recommendations
    rec = result['recommendation']
    _section('RECOMMENDATIONS & SAND CONTROL')
    for action in rec['actions']:
        ws1.write(r, 0, f'• {action}')
        r += 1
    if rec['mechanisms']:
        ws1.write(r, 0, 'Sand Control Mechanisms:', key_fmt)
        r += 1
        for m in rec['mechanisms']:
            ws1.write(r, 0, f'  ↳ {m}')
            r += 1
    _row('Allowable Rate', f"{rec['allowable_qg_mmscfd']:.2f} MMscfd")
    r += 1

    # Forecast summary
    total_sand = fdf['cumulative_sand_kg'].iloc[-1] if len(fdf) else 0.0
    peak_rate  = fdf['sand_rate_g_s'].max() if len(fdf) else 0.0
    rc         = fdf['risk_level'].value_counts()
    days_high  = int(rc.get('HIGH', 0) + rc.get('SEVERE', 0) + rc.get('CRITICAL', 0))
    _section('FORECAST SUMMARY')
    _row('Total Sand Production', f"{total_sand:.3f} kg  ({total_sand * 2.205:.3f} lb)")
    _row('Peak Sand Rate', f"{peak_rate:.5f} g/s")
    _row('Days at HIGH+ Risk', f"{days_high} / {len(fdf)}")
    _row('Final Reservoir Pressure',
         f"{fdf['pi_bar'].iloc[-1]:.1f} bar" if len(fdf) else 'N/A')
    _row('Final Gas Rate',
         f"{fdf['qg_mmscfd'].iloc[-1]:.2f} MMscfd" if len(fdf) else 'N/A')
    r += 1

    # Mechanical specifications
    specs = result.get('recommendation', {}).get('control_specs', {})
    if specs:
        _section('MECHANICAL SAND CONTROL SPECIFICATIONS')
        ws1.write(r, 0, f'Formation D50: {inputs.get("grain_size_d50_mm", 0.25)} mm  |  '
                        f'Permeability: {inputs.get("permeability_md", 100):.0f} mD', key_fmt)
        r += 1
        SPEC_LABELS = {
            'wire_wrap_screen':  'Wire-Wrap Screen',
            'mesh_screen':       'Premium Mesh Screen',
            'sand_sleeve':       'Sand Sleeve',
            'gravel_pack':       'Gravel Pack',
            'frac_pack':         'Frac-Pack',
            'expandable_screen': 'Expandable Screen (ESS)',
        }
        FIELD_LABELS = {
            'slot_width_mm': 'Slot Width (mm)', 'slot_width_microns': 'Slot Width (µm)',
            'aperture_mm': 'Aperture (mm)', 'aperture_microns': 'Aperture (µm)',
            'od_mm': 'Outer Diameter (mm)', 'od_in': 'Outer Diameter (in)',
            'id_mm': 'Inner Diameter (mm)', 'wall_thickness_mm': 'Wall Thickness (mm)',
            'joint_length_m': 'Joint Length (m)', 'sleeve_length_m': 'Sleeve Length (m)',
            'port_count_per_joint': 'Ports / Joint', 'port_diameter_mm': 'Port Dia (mm)',
            'total_port_area_mm2': 'Total Port Area (mm²)',
            'inner_screen_slot_mm': 'Inner Screen Slot (mm)',
            'inner_screen_slot_microns': 'Inner Screen Slot (µm)',
            'gravel_grade': 'Gravel Grade', 'gravel_d50_mm': 'Gravel D50 (mm)',
            'gravel_d_range_mm': 'Gravel Size Range (mm)',
            'screen_slot_mm': 'Screen Slot (mm)', 'screen_slot_microns': 'Screen Slot (µm)',
            'screen_od_mm': 'Screen OD (mm)', 'proppant_grade': 'Proppant Grade',
            'pre_expansion_od_mm': 'Pre-Expansion OD (mm)',
            'post_expansion_od_mm': 'Post-Expansion OD (mm)',
            'note': 'Note',
        }
        SKIP_FIELDS = {'type', 'wire_material', 'base_pipe', 'material', 'layer_description',
                       'actuation', 'carrier_fluid', 'recommended_for', 'filter_layers',
                       'saucier_factor', 'slot_microns'}
        for spec_key, sp in specs.items():
            ws1.write(r, 0, f'  ▸ {SPEC_LABELS.get(spec_key, spec_key)}', key_fmt)
            ws1.write(r, 1, sp.get('type', ''))
            r += 1
            for fk, fv in sp.items():
                if fk in SKIP_FIELDS or fk == 'type':
                    continue
                flabel = FIELD_LABELS.get(fk, fk.replace('_', ' ').title())
                ws1.write(r, 0, f'      {flabel}')
                ws1.write(r, 1, str(fv), val_fmt)
                r += 1
            r += 1
        r += 1

    # Well parameters
    _section('WELL PARAMETERS')
    params = [
        ('Gas Flow Rate (Qg)',        f"{inputs['qg_mmscfd']:.1f} MMscfd"),
        ('Reservoir Pressure (Pi)',   f"{inputs['pi_bar']:.1f} bar"),
        ('BHFP',                      f"{inputs['bhfp_bar']:.1f} bar"),
        ('Drawdown',                  f"{inputs['pi_bar'] - inputs['bhfp_bar']:.1f} bar"),
        ('Critical Drawdown (CDP)',   f"{inputs['cdp_bar']:.1f} bar"),
        ('Water Cut',                 f"{inputs['water_cut_frac']*100:.1f}%"),
        ('Cumulative Production',     f"{inputs['cumulative_prod_bscf']:.1f} Bscf"),
        ('OGIP',                      f"{inputs.get('ogip_bscf', 500):.0f} Bscf"),
        ('Permeability',              f"{inputs['permeability_md']:.0f} mD"),
        ('UCS',                       f"{inputs['ucs_bar']:.0f} bar"),
        ('Choke Size',                f"{inputs['choke_size_64ths']}/64 in"),
    ]
    for k, v in params:
        _row(k, v)

    # ── Sheet 2: Forecast Data ────────────────────────────────────────────────
    ws2 = wb.add_worksheet('Forecast Data')
    f_cols    = ['date', 'day', 'qg_mmscfd', 'pi_bar', 'bhfp_bar', 'drawdown_bar',
                 'onset_probability', 'sand_rate_g_s', 'cumulative_sand_kg', 'risk_level']
    f_headers = ['Date', 'Day', 'Qg (MMscfd)', 'Pi (bar)', 'BHFP (bar)', 'Drawdown (bar)',
                 'Onset Prob', 'Sand Rate (g/s)', 'Cumul. Sand (kg)', 'Risk']
    f_widths  = [12, 6, 13, 10, 11, 15, 12, 16, 17, 11]

    for ci, (h, w) in enumerate(zip(f_headers, f_widths)):
        ws2.set_column(ci, ci, w)
        ws2.write(0, ci, h, header_fmt)

    for ri, row in fdf.iterrows():
        ws2.write(ri + 1, 0, row['date'].strftime('%Y-%m-%d'), date_fmt)
        ws2.write(ri + 1, 1, int(row['day']), int_fmt)
        ws2.write(ri + 1, 2, round(float(row['qg_mmscfd']), 3), num_fmt)
        ws2.write(ri + 1, 3, round(float(row['pi_bar']), 2), num_fmt)
        ws2.write(ri + 1, 4, round(float(row['bhfp_bar']), 2), num_fmt)
        ws2.write(ri + 1, 5, round(float(row['drawdown_bar']), 2), num_fmt)
        ws2.write(ri + 1, 6, round(float(row['onset_probability']), 4), num_fmt)
        ws2.write(ri + 1, 7, round(float(row['sand_rate_g_s']), 5), num_fmt)
        ws2.write(ri + 1, 8, round(float(row['cumulative_sand_kg']), 3), num_fmt)
        ws2.write(ri + 1, 9, row['risk_level'], risk_fmts.get(row['risk_level'], val_fmt))

    n_fdf = len(fdf)

    # ── Sheet 3: Envelope Data ────────────────────────────────────────────────
    ws3 = wb.add_worksheet('Envelope Data')
    e_headers = ['Qg (MMscfd)', 'Sand Rate (g/s)', 'Onset Prob']
    e_widths  = [14, 16, 13]
    for ci, (h, w) in enumerate(zip(e_headers, e_widths)):
        ws3.set_column(ci, ci, w)
        ws3.write(0, ci, h, header_fmt)
    for ri, row in curve.iterrows():
        ws3.write(ri + 1, 0, round(float(row['qg_mmscfd']), 3), num_fmt)
        ws3.write(ri + 1, 1, round(float(row['sand_rate_g_s']), 5), num_fmt)
        ws3.write(ri + 1, 2, round(float(row['onset_prob']), 4), num_fmt)
    n_env = len(curve)

    # ── Sheet 4: Charts ───────────────────────────────────────────────────────
    ws4 = wb.add_worksheet('Charts')
    ws4.set_column('A:A', 2)   # margin

    def _line_chart(sheet, cat_col, val_col, n_rows, title, x_label, y_label, color):
        ch = wb.add_chart({'type': 'line'})
        ch.add_series({
            'name': title,
            'categories': [sheet, 1, cat_col, n_rows, cat_col],
            'values':     [sheet, 1, val_col, n_rows, val_col],
            'line': {'color': color, 'width': 2},
            'marker': {'type': 'none'},
        })
        ch.set_title({'name': title})
        ch.set_x_axis({'name': x_label})
        ch.set_y_axis({'name': y_label})
        ch.set_legend({'none': True})
        ch.set_size({'width': 480, 'height': 300})
        return ch

    def _scatter_chart(sheet, cat_col, val_col, n_rows, title, x_label, y_label, color):
        ch = wb.add_chart({'type': 'scatter'})
        ch.add_series({
            'name': title,
            'categories': [sheet, 1, cat_col, n_rows, cat_col],
            'values':     [sheet, 1, val_col, n_rows, val_col],
            'marker': {'type': 'circle', 'size': 5,
                       'fill': {'color': color}, 'border': {'color': color}},
            'line': {'none': True},
        })
        ch.set_title({'name': title})
        ch.set_x_axis({'name': x_label})
        ch.set_y_axis({'name': y_label})
        ch.set_legend({'none': True})
        ch.set_size({'width': 480, 'height': 300})
        return ch

    # i. Cumulative Sand vs Day  (col 1=day, col 8=cumul_sand)
    ch1 = _line_chart('Forecast Data', 1, 8, n_fdf,
                      'Cumulative Sand vs Day', 'Day', 'Cumulative Sand (kg)', '#e74c3c')
    ws4.insert_chart('B2', ch1)

    # ii. Sand Rate vs Gas Rate  (col 2=qg, col 7=sand_rate)
    ch2 = _scatter_chart('Forecast Data', 2, 7, n_fdf,
                         'Sand Rate vs Gas Rate', 'Gas Rate (MMscfd)', 'Sand Rate (g/s)', '#e67e22')
    ws4.insert_chart('K2', ch2)

    # iii. Onset Probability vs Qg  (col 0=qg, col 2=onset_prob, from envelope)
    ch3 = _line_chart('Envelope Data', 0, 2, n_env,
                      'Onset Probability vs Qg', 'Gas Rate (MMscfd)', 'Onset Probability', '#8e44ad')
    ws4.insert_chart('B18', ch3)

    # iv. Drawdown vs Sand Rate  (col 5=drawdown, col 7=sand_rate)
    ch4 = _scatter_chart('Forecast Data', 5, 7, n_fdf,
                         'Drawdown vs Sand Rate', 'Drawdown (bar)', 'Sand Rate (g/s)', '#3498db')
    ws4.insert_chart('K18', ch4)

    # ── Sheet 5: Model Validation Comparison ─────────────────────────────────
    # Loads real training data, runs the model on it, and compares actual vs
    # predicted — gives a direct visual measure of model accuracy.
    if pipeline is not None:
        master_path = Path(__file__).parent / 'data' / 'MASTER_TRAINING_DATA.csv'
        val_df = None
        if master_path.exists():
            raw = pd.read_csv(master_path)
            # Prefer real data rows; fall back to all rows if none tagged
            if '_source' in raw.columns:
                real = raw[~raw['_source'].str.startswith('synthetic', na=False)]
                val_df = real if len(real) >= 5 else raw
            else:
                val_df = raw
            # Cap at 200 rows to keep report generation fast
            val_df = val_df.sample(min(200, len(val_df)), random_state=42).reset_index(drop=True)

        if val_df is not None and len(val_df):
            from src.features import engineer_features

            required = ['qg_mmscfd', 'bhfp_bar', 'pi_bar', 'cdp_bar',
                        'sand_onset', 'sand_rate_g_s']
            val_df = val_df.dropna(subset=[c for c in required if c in val_df.columns])
            val_clean = val_df.drop(columns=['_source'], errors='ignore')

            try:
                feat = engineer_features(val_clean)
                pred_onset_prob = pipeline.onset_model.predict_proba(feat)
                pred_rate_raw   = pipeline.rate_model.predict(feat)
                pred_rate_gated = pred_rate_raw * pred_onset_prob

                # Apply same choke physics correction as pipeline.predict()
                choke_ref = np.clip(
                    48.0 * np.sqrt(val_clean['qg_mmscfd'].values / 25.0), 8.0, 64.0)
                choke_user = val_clean.get('choke_size_64ths',
                                           pd.Series(48, index=val_clean.index)).values
                choke_factor = (choke_user / np.maximum(choke_ref, 8.0)) ** 0.35
                pred_rate_final = pred_rate_gated * choke_factor

                actual_rate   = val_df['sand_rate_g_s'].values
                actual_onset  = val_df['sand_onset'].values
                error         = pred_rate_final - actual_rate

                ws5 = wb.add_worksheet('Validation')
                ws5.set_column('A:A', 8)
                ws5.set_column('B:C', 20)
                ws5.set_column('D:E', 18)
                ws5.set_column('F:F', 18)

                v_headers = ['Row', 'Actual Rate (g/s)', 'Predicted Rate (g/s)',
                             'Actual Onset', 'Predicted Onset Prob', 'Error (g/s)']
                for ci, h in enumerate(v_headers):
                    ws5.write(0, ci, h, header_fmt)

                for ri in range(len(val_df)):
                    ws5.write(ri + 1, 0, ri + 1, int_fmt)
                    ws5.write(ri + 1, 1, round(float(actual_rate[ri]),   6), num_fmt)
                    ws5.write(ri + 1, 2, round(float(pred_rate_final[ri]), 6), num_fmt)
                    ws5.write(ri + 1, 3, int(actual_onset[ri]),              int_fmt)
                    ws5.write(ri + 1, 4, round(float(pred_onset_prob[ri]), 4), num_fmt)
                    ws5.write(ri + 1, 5, round(float(error[ri]), 6),         num_fmt)

                n_val = len(val_df)

                # ── Sheet 6: Validation Charts ────────────────────────────────
                ws6 = wb.add_worksheet('Validation Charts')
                ws6.set_column('A:A', 2)

                # v. Actual vs Predicted Rate — two-series line chart (row index)
                ch5 = wb.add_chart({'type': 'line'})
                ch5.add_series({
                    'name':       'Actual Sand Rate',
                    'categories': ['Validation', 1, 0, n_val, 0],
                    'values':     ['Validation', 1, 1, n_val, 1],
                    'line': {'color': '#2ecc71', 'width': 1.5},
                    'marker': {'type': 'none'},
                })
                ch5.add_series({
                    'name':       'Predicted Sand Rate',
                    'categories': ['Validation', 1, 0, n_val, 0],
                    'values':     ['Validation', 1, 2, n_val, 2],
                    'line': {'color': '#e74c3c', 'width': 1.5, 'dash_type': 'dash'},
                    'marker': {'type': 'none'},
                })
                ch5.set_title({'name': 'Model Validation: Actual vs Predicted Sand Rate'})
                ch5.set_x_axis({'name': 'Sample Index'})
                ch5.set_y_axis({'name': 'Sand Rate (g/s)'})
                ch5.set_legend({'position': 'bottom'})
                ch5.set_size({'width': 600, 'height': 320})
                ws6.insert_chart('B2', ch5)

                # vi. Actual vs Predicted — scatter (perfect model = y=x diagonal)
                ch6 = wb.add_chart({'type': 'scatter'})
                ch6.add_series({
                    'name':       'Predicted vs Actual',
                    'categories': ['Validation', 1, 1, n_val, 1],
                    'values':     ['Validation', 1, 2, n_val, 2],
                    'marker': {'type': 'circle', 'size': 5,
                               'fill': {'color': '#3498db'},
                               'border': {'color': '#2980b9'}},
                    'line': {'none': True},
                })
                ch6.set_title({'name': 'Actual vs Predicted Rate  (perfect model = diagonal)'})
                ch6.set_x_axis({'name': 'Actual Sand Rate (g/s)'})
                ch6.set_y_axis({'name': 'Predicted Sand Rate (g/s)'})
                ch6.set_legend({'none': True})
                ch6.set_size({'width': 400, 'height': 320})
                ws6.insert_chart('M2', ch6)

                # vii. Onset Probability comparison
                ch7 = wb.add_chart({'type': 'line'})
                ch7.add_series({
                    'name':       'Actual Onset (0/1)',
                    'categories': ['Validation', 1, 0, n_val, 0],
                    'values':     ['Validation', 1, 3, n_val, 3],
                    'line': {'color': '#2ecc71', 'width': 1},
                    'marker': {'type': 'none'},
                })
                ch7.add_series({
                    'name':       'Predicted Onset Prob',
                    'categories': ['Validation', 1, 0, n_val, 0],
                    'values':     ['Validation', 1, 4, n_val, 4],
                    'line': {'color': '#8e44ad', 'width': 1.5, 'dash_type': 'dash'},
                    'marker': {'type': 'none'},
                })
                ch7.set_title({'name': 'Onset: Actual (0/1) vs Predicted Probability'})
                ch7.set_x_axis({'name': 'Sample Index'})
                ch7.set_y_axis({'name': 'Value', 'min': 0, 'max': 1})
                ch7.set_legend({'position': 'bottom'})
                ch7.set_size({'width': 600, 'height': 320})
                ws6.insert_chart('B20', ch7)

            except Exception:
                pass  # validation sheet is optional — never break the report

    wb.close()
    buf.seek(0)
    return buf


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

    # ── Mechanical Sand Control Specifications ────────────────────────────────
    specs = rec.get('control_specs', {})
    if specs:
        st.divider()
        st.markdown("#### Mechanical Sand Control — Equipment Specifications")
        st.caption(
            f"Sized for D50 = {inputs['grain_size_d50_mm']} mm | "
            f"k = {inputs['permeability_md']:.0f} mD | "
            "Confirm OD against actual completion string before procurement."
        )

        SPEC_ORDER = [
            ("wire_wrap_screen",  "Wire-Wrap Screen (Johnson V-wire)",    "#3498db"),
            ("mesh_screen",       "Premium Mesh Screen (Sintered SS)",    "#8e44ad"),
            ("sand_sleeve",       "Sand Sleeve (Mechanical Open/Close)",  "#27ae60"),
            ("gravel_pack",       "Gravel Pack",                          "#e67e22"),
            ("frac_pack",         "Frac-Pack",                            "#e74c3c"),
            ("expandable_screen", "Expandable Sand Screen (ESS)",         "#2c3e50"),
        ]

        _FIELD_LABELS = {
            "slot_width_mm":             "Slot Width (mm)",
            "slot_width_microns":        "Slot Width (µm)",
            "aperture_mm":               "Aperture (mm)",
            "aperture_microns":          "Aperture (µm)",
            "od_mm":                     "Outer Diameter (mm)",
            "od_in":                     "Outer Diameter (in)",
            "id_mm":                     "Inner Diameter (mm)",
            "wall_thickness_mm":         "Wall Thickness (mm)",
            "joint_length_m":            "Joint Length (m)",
            "wire_material":             "Wire / Material",
            "base_pipe":                 "Base Pipe",
            "filter_layers":             "Filter Layers",
            "layer_description":         "Layer Stack",
            "material":                  "Material",
            "inner_screen_slot_mm":      "Inner Screen Slot (mm)",
            "inner_screen_slot_microns": "Inner Screen Slot (µm)",
            "inner_screen_od_mm":        "Inner Screen OD (mm)",
            "sleeve_length_m":           "Sleeve Length (m)",
            "port_count_per_joint":      "Ports per Joint",
            "port_diameter_mm":          "Port Diameter (mm)",
            "total_port_area_mm2":       "Total Port Area (mm²)",
            "actuation":                 "Actuation",
            "gravel_grade":              "Gravel Grade",
            "gravel_d50_mm":             "Gravel D50 (mm)",
            "gravel_d_range_mm":         "Gravel Size Range (mm)",
            "saucier_factor":            "Saucier Factor",
            "screen_slot_mm":            "Screen Slot (mm)",
            "screen_slot_microns":       "Screen Slot (µm)",
            "screen_od_mm":              "Screen OD (mm)",
            "carrier_fluid":             "Carrier Fluid",
            "proppant_grade":            "Proppant Grade",
            "proppant_d50_mm":           "Proppant D50 (mm)",
            "recommended_for":           "Recommended For",
            "pre_expansion_od_mm":       "Pre-Expansion OD (mm)",
            "post_expansion_od_mm":      "Post-Expansion OD (mm)",
            "slot_microns":              "Aperture (µm)",
            "note":                      "Note",
        }
        _SKIP = {"type"}   # shown as header, not as a row

        visible = [(k, lbl, col) for k, lbl, col in SPEC_ORDER if k in specs]
        tabs = st.tabs([lbl for _, lbl, _ in visible])

        for tab, (key, lbl, color_hex) in zip(tabs, visible):
            with tab:
                sp = specs[key]
                st.markdown(
                    f"<div style='border-left:4px solid {color_hex};"
                    f"padding:4px 12px;border-radius:3px;margin-bottom:8px;"
                    f"background:{color_hex}11'>"
                    f"<b>{sp.get('type', lbl)}</b></div>",
                    unsafe_allow_html=True,
                )
                rows = []
                for field_key, val in sp.items():
                    if field_key in _SKIP or field_key == "type":
                        continue
                    label = _FIELD_LABELS.get(field_key, field_key.replace("_", " ").title())
                    rows.append({"Parameter": label, "Value": str(val)})
                if rows:
                    st.table(pd.DataFrame(rows).set_index("Parameter"))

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
    etab1, etab2, etab3, etab4 = st.tabs([
        "Sand Rate vs. Qg",
        "Onset Probability vs. Qg",
        "Drawdown vs. Sand Rate",
        "Sand Rate vs. Gas Rate",
    ])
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
    with etab3:
        st.plotly_chart(
            drawdown_vs_sandrate_plot(forecast_df),
            use_container_width=True,
        )
        st.caption("Each point is one forecast day — colour = risk level at that day.")
    with etab4:
        st.plotly_chart(
            sandrate_vs_gasrate_plot(forecast_df),
            use_container_width=True,
        )
        st.caption("Shows how sand rate responds to declining gas rate over the forecast period.")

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

    # ── Report Generation ─────────────────────────────────────────────────────
    st.divider()
    st.markdown("#### Generate Report")
    st.markdown(
        "Export an Excel report with 4 charts, recommendations, and the full "
        "forecast table. Choose which days to include and the report start date."
    )

    rcol1, rcol2 = st.columns([1, 1])
    with rcol1:
        report_start_date = st.date_input(
            "Report Start Date (Day 0 = this date)",
            value=pd.Timestamp.today().date(),
        )
    with rcol2:
        day_range = st.slider(
            "Include Days",
            min_value=0, max_value=int(horizon_days),
            value=(0, int(horizon_days)),
            help="Only rows within this day range will appear in the report",
        )

    if st.button("Generate Excel Report", type="primary"):
        with st.spinner("Building report..."):
            try:
                report_buf = generate_excel_report(
                    forecast_df=forecast_df,
                    curve=curve,
                    inputs=inputs,
                    result=result,
                    day_start=day_range[0],
                    day_end=day_range[1],
                    start_date=pd.Timestamp(report_start_date),
                    pipeline=pipeline,
                )
                fname = (f"MB4_sand_forecast_"
                         f"{pd.Timestamp(report_start_date).strftime('%Y%m%d')}"
                         f"_day{day_range[0]}-{day_range[1]}.xlsx")
                st.download_button(
                    label="Download Excel Report",
                    data=report_buf,
                    file_name=fname,
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                st.success(
                    f"Report ready — {day_range[1] - day_range[0] + 1} days included "
                    f"({pd.Timestamp(report_start_date).strftime('%Y-%m-%d')} → "
                    f"{(pd.Timestamp(report_start_date) + pd.Timedelta(days=day_range[1])).strftime('%Y-%m-%d')}). "
                    "Click the button above to download."
                )
            except ImportError as e:
                st.error(f"{e}\n\nRun:  pip install xlsxwriter")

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
