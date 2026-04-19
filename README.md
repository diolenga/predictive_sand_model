# Predictive Model for Sand Production in Gas Wells

This is a petroleum/reservoir engineering challenge that combines geomechanics, fluid dynamics, and ML/statistical modeling. Here's a full breakdown:

---

## 1. Understanding Sand Production in Gas Wells

Sand production occurs when formation sand grains are dislodged and transported with produced fluids. In gas wells, the driving forces are different from oil wells due to higher velocities and compressibility effects.

### Root Causes

**Geomechanical Causes**
- Reduction in effective stress around the wellbore (near-wellbore stress arching collapse)
- Exceeding the **formation's compressive strength (UCS)** — Unconfined Compressive Strength
- Tensile failure at the perforation tunnels
- Shear failure due to pore pressure drawdown
- **Depletion-driven compaction** — as reservoir pressure drops, effective stress increases, crushing weak sandstone

**Fluid Dynamics Causes**
- Drag forces from high gas velocity mobilizing loose grains
- **Critical flow velocity** — above a threshold, drag force exceeds the grain's cohesive/frictional resistance
- Water influx weakening cementation between sand grains (capillary pressure loss)
- Condensate banking in gas-condensate systems changing near-wellbore saturation

**Formation/Petrophysical Causes**
- Low cementation — poorly consolidated sandstone
- High clay content (especially kaolinite, smectite) — swelling clays weaken the matrix
- Thin pay zones with interbedded shale
- Natural fractures intersecting perforations

---

## 2. Data Requirements for the Predictive Model

### A. Static (Formation) Data
| Parameter | Source | Why It Matters |
|---|---|---|
| Unconfined Compressive Strength (UCS) | Core tests / wireline correlations | Primary failure criterion |
| Young's Modulus & Poisson's Ratio | Core / sonic logs | Elastic deformation |
| Internal Friction Angle (φ) | Triaxial tests | Mohr-Coulomb failure |
| Cohesion (C) | Triaxial tests | Grain bonding strength |
| Permeability (k) | Core / well tests | Drag force magnitude |
| Porosity (φ) | Core / neutron-density logs | Void structure |
| Grain size distribution (D50) | Sieve analysis | Mobility threshold |
| Clay content & type | XRD analysis | Cementation sensitivity |
| Shaliness (Vsh) | Gamma ray log | Interbedded weakness |
| Initial pore pressure (Pi) | MDT / DST | Effective stress baseline |

### B. Dynamic (Production) Data
| Parameter | Source |
|---|---|
| Wellhead flowing pressure (WHFP) | Surface gauges |
| Bottomhole flowing pressure (BHFP) | Downhole gauges / correlation |
| Gas flow rate (Qg) | Meters |
| Water cut / GOR | Separator tests |
| Wellhead temperature | Surface sensors |
| Cumulative production | Production database |
| Sand production rate (kg/day or pptb) | Sand probes / pot catchers |
| Choke size / setting | Control system |

### C. Operational History
- Drawdown history (pressure differential over time)
- Rate change events (sudden rate increases = sand spikes)
- Workover / perforation history
- Any prior sand control completions

---

## 3. Model Architecture

The model has **three functional layers**:

```
┌─────────────────────────────────────────────────────────────────┐
│  LAYER 1: Sand Onset Prediction                                 │
│  → "Will sand be produced at this flow rate / drawdown?"        │
│  (Classification: Yes / No + Probability)                       │
├─────────────────────────────────────────────────────────────────┤
│  LAYER 2: Sand Rate Quantification                              │
│  → "How much sand per day at Q m³/day?"                         │
│  (Regression: kg/day or g/m³ of gas)                            │
├─────────────────────────────────────────────────────────────────┤
│  LAYER 3: Control Recommendation Engine                         │
│  → "What mechanism & rate limit to apply?"                      │
│  (Rule-based + ML: outputs choke setting, MPFM threshold, etc.) │
└─────────────────────────────────────────────────────────────────┘
```

### Layer 1 — Sand Onset (Geomechanical Threshold)

Use the **Mohr-Coulomb failure criterion** combined with a wellbore stress model:

```
Sanding onset when:
σ_eff ≥ C·cos(φ) + σ_n·sin(φ)

Where:
  σ_eff = effective principal stress at perforation face
  C     = cohesion
  φ     = friction angle
```

Supplement with **Critical Drawdown Pressure (CDP)** estimation:
```
CDP = f(UCS, Biot coefficient, pore pressure, perforation geometry)
```

When **BHFP < Pi - CDP**, sanding is predicted.

### Layer 2 — Sand Rate Regression

Train a **Gradient Boosting or Random Forest regressor** on historical data:

```python
Features:
  X = [Qg, BHFP, drawdown (Pi - BHFP), water_cut,
       cumulative_production, choke_size, 
       UCS, porosity, permeability, clay_content]

Target:
  y = sand_rate (kg/day)
```

A physics-informed enhancement uses the **drag force formulation**:
```
F_drag = β · μ_g · v_s · (1 - φ)² / φ³

Where v_s = superficial gas velocity in perforations
```

This can be used as an engineered feature fed into the ML model.

### Layer 3 — Control Recommendation Engine

Map predicted sand rate to a decision matrix:

| Sand Rate (pptb) | Risk Level | Recommended Action |
|---|---|---|
| < 0.1 | Low | Monitor — no action |
| 0.1 – 1.0 | Moderate | Reduce choke by 10–15%, increase sampling |
| 1.0 – 5.0 | High | Reduce to critical flow rate threshold, inspect sand liner |
| 5.0 – 20 | Severe | Shut in well, evaluate gravel pack / frac pack |
| > 20 | Critical | Emergency shut-in, run coiled tubing cleanout |

---

## 4. Sand Control Mechanisms the Model Should Recommend

### Mechanical Controls
- **Gravel Pack** — Sized gravel placed between perforations and liner to filter sand; model recommends when sustained sand > 1 pptb
- **Frac Pack** — Hydraulic fracture + gravel pack combo; recommended for low-permeability formations
- **Sand Screens (Wire Wrapped, Premium Mesh)** — Selected based on D50 grain size (screen aperture = 0.5–0.6 × D10)
- **Expandable Sand Screens (ESS)** — For non-uniform bore wells
- **Slotted Liners** — Low-cost option for moderate consolidation

### Rate/Drawdown Management Controls
- **Maximum Sand-Free Rate (MSFR)** — Model's primary output per well per depletion stage
- **Managed Pressure Drawdown** — Gradual increase protocol at startup
- **Choke Management Schedule** — Rate ramp-up curve to avoid pressure transient-induced sanding
- **Velocity Strings** — Reduce tubular ID to maintain minimum transport velocity while limiting wellbore velocity

### Chemical Controls (for model to flag)
- **Sand consolidation resins** (furfuryl alcohol, phenolic) — recommended for low-permeability, shallow wells
- **Resin-coated proppants** — Post-frac sand control
- **Clay stabilizers** — When kaolinite/smectite content > 5% (flag from XRD data)

---

## 5. Model Development Workflow

```
1. Data Collection & QC
   → Clean production data, normalize units, remove outliers

2. Exploratory Data Analysis
   → Correlation: sand_rate vs Qg, drawdown, cumulative depletion
   → Time-series plots: sand spikes aligned with rate change events

3. Feature Engineering
   → Compute: superficial velocity, drawdown ratio, depletion index
   → Encode: choke position, completion type

4. Geomechanical Baseline
   → Calculate CDP per well from log-derived UCS correlation
   → Flag wells operating below CDP threshold

5. Model Training
   → Split: 70% train / 15% val / 15% test
   → Algorithms: XGBoost, LightGBM, LSTM (for time-series sand spikes)
   → Hyperparameter tuning: cross-validation on time-series folds

6. Validation
   → Compare predicted sand onset events vs actual historical events
   → RMSE / MAE on sand rate regression
   → Precision/Recall on sand onset classification

7. Recommendation Engine Integration
   → Link predicted sand rate to control matrix
   → Output: allowable Qg, recommended choke, flag for mechanical review

8. Deployment
   → Dashboard with real-time SCADA feed
   → Alert system when predicted sand > threshold
   → Monthly model retraining with new production data
```

---

## 6. Key Algorithms Summary

| Model Component | Recommended Algorithm |
|---|---|
| Sand onset classification | XGBoost Classifier + Mohr-Coulomb physics |
| Sand rate prediction | LightGBM / Random Forest Regressor |
| Time-series spike detection | LSTM / Temporal Convolutional Network |
| Feature importance | SHAP values (explainability for engineers) |
| Anomaly detection | Isolation Forest (unsupervised, early warning) |

---

## 7. Deliverables / Model Outputs per Flow Rate

For any given **Qg (flow rate)** input, the model should return:

```
INPUT:  Qg = 5.2 MMscfd, BHFP = 1,450 psi, WC = 3%

OUTPUT:
  ├── Sand Onset Risk:     HIGH (87% probability)
  ├── Predicted Sand Rate: 3.4 kg/day (2.1 pptb)
  ├── Max Sand-Free Rate:  3.8 MMscfd
  ├── Recommended Action:  Reduce choke to 32/64" 
  ├── Mechanism Flag:      Evaluate gravel pack (sustained > 6 months)
  └── Alert:               Monitor erosion on 3" flowline bend
```

---

This framework gives you a full production-ready design. The next step would be deciding on your tech stack — Python (scikit-learn, XGBoost, PyTorch for LSTM) with a dashboard in Streamlit or Dash is a practical starting point. Would you like me to build a working prototype of any specific layer of this model?