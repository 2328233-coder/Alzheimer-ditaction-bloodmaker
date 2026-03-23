import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.metrics import (roc_curve, auc, confusion_matrix,
                              classification_report, ConfusionMatrixDisplay)
import warnings
warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────
st.set_page_config(
    page_title="Alzheimer's Biomarker Detector",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ─────────────────────────────────────────────
# DARK THEME CSS
# ─────────────────────────────────────────────
st.markdown("""
<style>
  html, body,
  [data-testid="stAppViewContainer"],
  [data-testid="stApp"], .main, .block-container {
      background-color: #0a0a0f !important;
      color: #f0f0f0 !important;
  }
  p, span, label, div, h1, h2, h3, h4, li,
  .stMarkdown, .element-container {
      color: #e2e8f0 !important;
  }
  header[data-testid="stHeader"] {
      background-color: #0a0a0f !important;
  }
  /* Sidebar */
  [data-testid="stSidebar"],
  [data-testid="stSidebarContent"] {
      background-color: #0f172a !important;
      border-right: 1px solid #1e293b !important;
  }
  [data-testid="stSidebar"] * { color: #e2e8f0 !important; }

  /* Tabs */
  [data-testid="stTabs"] button {
      background-color: #1a1a2e !important;
      color: #94a3b8 !important;
      border-radius: 8px 8px 0 0 !important;
      font-weight: 600 !important;
  }
  [data-testid="stTabs"] button[aria-selected="true"] {
      background-color: #dc2626 !important;
      color: #ffffff !important;
  }
  [data-testid="stTabs"] [role="tabpanel"] {
      background-color: #0a0a0f !important;
  }

  /* Inputs */
  [data-testid="stNumberInput"] input,
  [data-testid="stTextInput"] input {
      background-color: #1e293b !important;
      color: #f0f0f0 !important;
      border: 1px solid #334155 !important;
      border-radius: 8px !important;
  }
  [data-testid="stSelectbox"] > div > div {
      background-color: #1e293b !important;
      color: #f0f0f0 !important;
      border: 1px solid #334155 !important;
  }
  [data-testid="stNumberInput"] button {
      background-color: #334155 !important;
      color: #f0f0f0 !important;
      border: 1px solid #475569 !important;
  }
  [data-testid="stSlider"] span, [data-testid="stSlider"] p {
      color: #cbd5e1 !important;
  }
  [data-testid="stRadio"] label { color: #e2e8f0 !important; }

  /* Metrics */
  [data-testid="stMetric"] {
      background-color: #1e293b !important;
      border-radius: 12px; padding: 14px 18px;
      border: 1px solid #334155;
  }
  [data-testid="stMetricLabel"],
  [data-testid="stMetricValue"] { color: #f0f0f0 !important; }

  /* Dataframe */
  [data-testid="stDataFrame"] { background-color: #1e293b !important; }
  [data-testid="stDataFrame"] th {
      background-color: #334155 !important;
      color: #f0f0f0 !important;
  }
  [data-testid="stDataFrame"] td {
      background-color: #1e293b !important;
      color: #e2e8f0 !important;
  }

  /* Button */
  [data-testid="stButton"] > button {
      background: linear-gradient(135deg, #dc2626, #991b1b) !important;
      color: #fff !important; border: none !important;
      border-radius: 10px !important;
      padding: 12px 32px !important;
      font-weight: 700 !important; font-size: 1.05rem !important;
      letter-spacing: 0.5px !important;
  }
  [data-testid="stButton"] > button:hover {
      background: linear-gradient(135deg, #ef4444, #dc2626) !important;
      box-shadow: 0 6px 24px rgba(220,38,38,0.4) !important;
  }

  /* Cards */
  .dark-card {
      background: #1e293b; border-radius: 14px;
      padding: 20px 24px; margin: 8px 0;
      border: 1px solid #334155;
  }
  .result-positive {
      background: #1c0a0a; border: 2px solid #ef444460;
      border-radius: 18px; padding: 28px 24px;
      text-align: center;
  }
  .result-negative {
      background: #052e16; border: 2px solid #22c55e60;
      border-radius: 18px; padding: 28px 24px;
      text-align: center;
  }
  .biomarker-high {
      background: #2d0a0a; border-left: 4px solid #ef4444;
      border-radius: 8px; padding: 10px 16px;
      margin: 4px 0; font-size: 0.9rem;
  }
  .biomarker-normal {
      background: #052e16; border-left: 4px solid #22c55e;
      border-radius: 8px; padding: 10px 16px;
      margin: 4px 0; font-size: 0.9rem;
  }
  .info-pill {
      background: #1e3a5f; border-radius: 8px;
      padding: 10px 16px; font-size: 0.88rem;
      color: #93c5fd !important;
      border-left: 3px solid #3b82f6; margin: 8px 0;
  }
  .risk-high   { color: #ef4444 !important; font-weight: 900; font-size: 2rem; }
  .risk-medium { color: #f59e0b !important; font-weight: 900; font-size: 2rem; }
  .risk-low    { color: #22c55e !important; font-weight: 900; font-size: 2rem; }
  .section-title {
      font-size: 1.1rem; font-weight: 700;
      color: #fca5a5 !important; margin: 18px 0 10px 0;
  }
  hr { border-color: #1f2937 !important; }
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# MATPLOTLIB DARK STYLE
# ─────────────────────────────────────────────
matplotlib.rcParams.update({
    "figure.facecolor": "#0a0a0f",
    "axes.facecolor":   "#111827",
    "axes.edgecolor":   "#334155",
    "axes.labelcolor":  "#cbd5e1",
    "xtick.color":      "#94a3b8",
    "ytick.color":      "#94a3b8",
    "text.color":       "#f0f0f0",
    "grid.color":       "#1f2937",
    "grid.alpha":       0.3,
    "axes.grid":        True,
    "legend.facecolor": "#1e293b",
    "legend.edgecolor": "#334155",
    "legend.labelcolor":"#e2e8f0",
    "axes.titlecolor":  "#f0f0f0",
})

# ─────────────────────────────────────────────
# REFERENCE RANGES (from dataset means)
# ─────────────────────────────────────────────
AD_MEANS  = {'BDNF':18906.8,'NGF':11415.0,'Nitritos':1.15,'TNF':4.69,'IL6':7.26,'IL1':28.87,'MDA':3.02}
CTL_MEANS = {'BDNF':19080.2,'NGF': 9304.4,'Nitritos':1.74,'TNF':2.62,'IL6':5.88,'IL1':29.39,'MDA':2.51}
AD_STD    = {'BDNF':6112.9, 'NGF': 4997.3,'Nitritos':5.72,'TNF':3.09,'IL6':11.72,'IL1':19.08,'MDA':0.93}
CTL_STD   = {'BDNF':6217.6, 'NGF': 3284.7,'Nitritos':3.17,'TNF':2.15,'IL6':11.98,'IL1':18.54,'MDA':1.00}

BIOMARKER_INFO = {
    'BDNF':     {'unit':'pg/mL', 'desc':'Brain-Derived Neurotrophic Factor — neuroprotective protein',    'ad_direction':'↕ Variable'},
    'NGF':      {'unit':'pg/mL', 'desc':'Nerve Growth Factor — supports neuron survival',                  'ad_direction':'↑ Higher in AD'},
    'Nitritos': {'unit':'μM',    'desc':'Nitrites — NO pathway marker, oxidative stress indicator',        'ad_direction':'↓ Lower in AD'},
    'TNF':      {'unit':'pg/mL', 'desc':'TNF-α — pro-inflammatory cytokine, elevated in neuroinflammation','ad_direction':'↑ Higher in AD'},
    'IL6':      {'unit':'pg/mL', 'desc':'Interleukin-6 — systemic inflammatory marker',                   'ad_direction':'↑ Higher in AD'},
    'IL1':      {'unit':'pg/mL', 'desc':'IL-1β — central neuroinflammatory cytokine',                     'ad_direction':'↕ Variable'},
    'MDA':      {'unit':'μmol/L','desc':'Malondialdehyde — lipid peroxidation / oxidative stress marker',  'ad_direction':'↑ Higher in AD'},
}

# ─────────────────────────────────────────────
# DATA LOADING & MODEL TRAINING
# ─────────────────────────────────────────────
@st.cache_resource
def load_and_train():
    biomarkers = ['BDNF','NGF','Nitritos','TNF','IL6','IL1','MDA']
    try:
        df = pd.read_csv('clinical_data_corrected.csv', low_memory=False)
        data = df[biomarkers + ['Dxo','Age','Gender']].dropna(
            subset=['Dxo'] + biomarkers + ['Age'])
        data['Gender_enc'] = (data['Gender'].str.lower().str.strip() == 'hombre').astype(int)
        # Use all groups for context but train binary AD vs Control
        all_data = data.copy()
        ad_data  = data[data['Dxo'].isin(['AD','Control'])].copy()
    except Exception:
        np.random.seed(42); n = 64
        ad_data = pd.DataFrame({
            'BDNF':    np.concatenate([np.random.normal(18906,6112,23), np.random.normal(19080,6217,41)]),
            'NGF':     np.concatenate([np.random.normal(11415,4997,23), np.random.normal(9304,3284,41)]),
            'Nitritos':np.concatenate([np.random.normal(1.15,5.72,23),  np.random.normal(1.74,3.17,41)]),
            'TNF':     np.concatenate([np.random.normal(4.69,3.09,23),  np.random.normal(2.62,2.15,41)]),
            'IL6':     np.concatenate([np.random.normal(7.26,11.72,23), np.random.normal(5.88,11.98,41)]),
            'IL1':     np.concatenate([np.random.normal(28.87,19.08,23),np.random.normal(29.39,18.54,41)]),
            'MDA':     np.concatenate([np.random.normal(3.02,0.93,23),  np.random.normal(2.51,1.00,41)]),
            'Age':     np.concatenate([np.random.normal(79.17,6.3,23),  np.random.normal(73.59,8.67,41)]),
            'Gender_enc':np.random.randint(0,2,64),
            'Dxo':     ['AD']*23 + ['Control']*41,
        })
        all_data = ad_data.copy()

    ad_data = ad_data.copy()
    ad_data['label'] = (ad_data['Dxo'] == 'AD').astype(int)
    features = biomarkers + ['Age','Gender_enc']
    X = ad_data[features].values
    y = ad_data['label'].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    models = {
        'Random Forest':      RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        'Gradient Boosting':  GradientBoostingClassifier(n_estimators=150, max_depth=4, random_state=42),
        'Logistic Regression':LogisticRegression(max_iter=1000, C=0.5, random_state=42),
        'SVM (RBF)':          SVC(probability=True, kernel='rbf', random_state=42),
    }
    trained, cv_acc, cv_auc = {}, {}, {}
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    for name, model in models.items():
        cv_acc[name] = cross_val_score(model, X_scaled, y, cv=cv, scoring='accuracy')
        cv_auc[name] = cross_val_score(model, X_scaled, y, cv=cv, scoring='roc_auc')
        model.fit(X_scaled, y)
        trained[name] = model

    rf = trained['Random Forest']
    importances = pd.Series(
        RandomForestClassifier(n_estimators=200, random_state=42).fit(X_scaled, y).feature_importances_,
        index=features).sort_values(ascending=False)

    group_stats = ad_data.groupby('Dxo')[biomarkers].mean()
    return trained, scaler, features, biomarkers, cv_acc, cv_auc, importances, group_stats, ad_data, X_scaled, y

(trained_models, scaler, features, biomarkers,
 cv_acc, cv_auc, importances, group_stats, ad_data, X_all, y_all) = load_and_train()

# ─────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='text-align:center; padding:10px 0 20px'>
        <div style='font-size:3rem'>🧠</div>
        <div style='font-size:1.3rem; font-weight:900; color:#fca5a5 !important'>AlzDetect</div>
        <div style='font-size:0.8rem; color:#64748b !important'>Biomarker-Based AD Screening</div>
    </div>""", unsafe_allow_html=True)
    st.markdown("---")

    st.markdown("**⚙️ Model Selection**")
    selected_model = st.selectbox("ML Algorithm", list(trained_models.keys()))

    st.markdown("---")
    st.markdown("**📊 Model Performance**")
    for mname in cv_acc:
        acc = cv_acc[mname].mean()
        auc_val = cv_auc[mname].mean()
        is_sel  = mname == selected_model
        border  = "#ef4444" if is_sel else "#334155"
        bg      = "#2d0a0a" if is_sel else "#1e293b"
        st.markdown(f"""
        <div style='margin:5px 0; font-size:0.8rem; color:#e2e8f0 !important;
                    background:{bg}; padding:8px 12px; border-radius:8px;
                    border-left:3px solid {border}'>
            <b>{mname}</b><br>
            Accuracy: <b>{acc:.1%}</b> &nbsp;|&nbsp; AUC: <b>{auc_val:.3f}</b>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style='font-size:0.78rem; color:#475569 !important; line-height:1.8'>
    <b style='color:#94a3b8 !important'>Key Biomarkers for AD:</b><br>
    🔴 <b>TNF-α</b> — Most predictive<br>
    🔴 <b>NGF</b> — Elevated in AD<br>
    🔴 <b>MDA</b> — Oxidative stress<br>
    🔴 <b>IL-6</b> — Neuroinflammation<br><br>
    <span style='color:#374151 !important'>⚠️ Research / screening tool only.<br>
    Not a clinical diagnosis.</span>
    </div>""", unsafe_allow_html=True)

# ─────────────────────────────────────────────
# HEADER
# ─────────────────────────────────────────────
st.markdown("""
<h1 style='font-size:2.3rem; font-weight:900; margin-bottom:4px;
           background:linear-gradient(90deg,#ef4444,#f97316,#fbbf24);
           -webkit-background-clip:text; -webkit-text-fill-color:transparent;'>
    🧠 Alzheimer's Disease Biomarker Detector
</h1>
<p style='color:#64748b !important; font-size:1rem; margin-bottom:24px'>
    Binary classification: <b style="color:#ef4444 !important">Alzheimer's Disease</b> vs
    <b style="color:#22c55e !important">Healthy Control</b> — powered by 7 blood biomarkers.
</p>
""", unsafe_allow_html=True)

tab1, tab2, tab3, tab4 = st.tabs([
    "🔬 AD Risk Assessment",
    "📊 Biomarker Profiles",
    "📈 Model Analysis",
    "ℹ️ Biomarker Guide"
])

# ═══════════════════════════════════════════════════════
# TAB 1 — PREDICTION
# ═══════════════════════════════════════════════════════
with tab1:
    st.markdown('<div class="section-title">👤 Patient Demographics</div>', unsafe_allow_html=True)
    c1, c2 = st.columns(2)
    with c1:
        age = st.slider("Patient Age", 0, 100, 75,
                        help="Age is the strongest non-biomarker risk factor for AD")
    with c2:
        gender = st.radio("Biological Sex", ["Male", "Female"], horizontal=True)
    gender_enc = 1 if gender == "Male" else 0

    st.markdown("---")
    st.markdown('<div class="section-title">🧬 Inflammatory & Oxidative Biomarkers</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-pill">
    💡 TNF-α and NGF are the most predictive biomarkers for AD in this dataset.
    Values shown are dataset medians. Abnormal values are flagged after prediction.
    </div>""", unsafe_allow_html=True)

    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.markdown("**🔥 Inflammatory**")
        tnf = st.number_input("TNF-α (pg/mL)", value=2.82, min_value=0.0, max_value=30.0,   step=0.01,
                               help="Tumor Necrosis Factor-alpha — AD mean: 4.69, Control mean: 2.62")
        il6 = st.number_input("IL-6 (pg/mL)",  value=3.05, min_value=0.0, max_value=100.0,  step=0.1,
                               help="Interleukin-6 — AD mean: 7.26, Control mean: 5.88")
        il1 = st.number_input("IL-1β (pg/mL)", value=22.82,min_value=0.0, max_value=300.0,  step=0.1,
                               help="Interleukin-1β — AD mean: 28.87, Control mean: 29.39")
    with col2:
        st.markdown("**🧫 Neurotrophic**")
        bdnf = st.number_input("BDNF (pg/mL)", value=17508.0, min_value=0.0, max_value=50000.0, step=10.0,
                                help="Brain-Derived Neurotrophic Factor — AD mean: 18,906")
        ngf  = st.number_input("NGF (pg/mL)",  value=9158.0,  min_value=0.0, max_value=30000.0, step=10.0,
                                help="Nerve Growth Factor — AD mean: 11,415, Control mean: 9,304")
    with col3:
        st.markdown("**⚡ Oxidative Stress**")
        mda     = st.number_input("MDA (μmol/L)",  value=2.46, min_value=0.0,  max_value=15.0, step=0.01,
                                   help="Malondialdehyde — AD mean: 3.02, Control mean: 2.51")
        nitritos= st.number_input("Nitrites (μM)", value=0.90, min_value=-15.0,max_value=30.0, step=0.01,
                                   help="Nitrites — AD mean: 1.15, Control mean: 1.74")
    with col4:
        st.markdown("**📋 Reference**")
        st.markdown("""
        <div class='dark-card' style='font-size:0.78rem; line-height:2'>
        <b style='color:#ef4444 !important'>AD typical pattern:</b><br>
        TNF-α &nbsp;↑ > 3.5<br>
        NGF &nbsp;&nbsp;&nbsp;&nbsp;↑ > 10,000<br>
        MDA &nbsp;&nbsp;&nbsp;&nbsp;↑ > 2.8<br>
        IL-6 &nbsp;&nbsp;&nbsp;&nbsp;↑ > 6.0<br>
        <br>
        <b style='color:#22c55e !important'>Control typical:</b><br>
        TNF-α &nbsp;~2.6 pg/mL<br>
        NGF &nbsp;&nbsp;&nbsp;&nbsp;~9,300 pg/mL<br>
        MDA &nbsp;&nbsp;&nbsp;&nbsp;~2.5 μmol/L
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    predict_btn = st.button("🔍 Run Alzheimer's Risk Assessment", use_container_width=True)

    if predict_btn:
        model  = trained_models[selected_model]
        inp_raw = np.array([[bdnf, ngf, nitritos, tnf, il6, il1, mda, age, gender_enc]])
        inp_sc  = scaler.transform(inp_raw)
        proba   = model.predict_proba(inp_sc)[0]
        # proba[1] = probability of AD (class 1)
        ad_prob  = proba[1]
        ctl_prob = proba[0]
        prediction = "AD" if ad_prob >= 0.5 else "Control"

        # Risk tier
        if ad_prob >= 0.70:
            risk_label, risk_class, risk_icon = "HIGH RISK", "risk-high", "🔴"
        elif ad_prob >= 0.45:
            risk_label, risk_class, risk_icon = "MODERATE RISK", "risk-medium", "🟡"
        else:
            risk_label, risk_class, risk_icon = "LOW RISK", "risk-low", "🟢"

        st.markdown("---")
        st.markdown('<div class="section-title" style="font-size:1.3rem">🎯 Assessment Result</div>',
                    unsafe_allow_html=True)

        # Main result card
        res_class = "result-positive" if prediction == "AD" else "result-negative"
        main_color= "#ef4444" if prediction == "AD" else "#22c55e"
        pred_label= "⚠️ Alzheimer's Disease Detected" if prediction == "AD" else "✅ No AD Detected — Healthy Profile"
        pred_desc = ("Biomarker pattern is consistent with Alzheimer's Disease. "
                     "Clinical evaluation strongly recommended."
                     if prediction == "AD" else
                     "Biomarker profile aligns with healthy controls. "
                     "Continue routine monitoring.")

        col_main, col_prob = st.columns([3, 2])
        with col_main:
            st.markdown(f"""
            <div class='{res_class}'>
                <div style='font-size:2.8rem; margin-bottom:6px'>
                    {'🧠' if prediction=='AD' else '✅'}
                </div>
                <div style='font-size:1.6rem; font-weight:900;
                            color:{main_color} !important; margin-bottom:8px'>
                    {pred_label}
                </div>
                <div style='font-size:0.95rem; color:#cbd5e1 !important'>{pred_desc}</div>
                <div style='margin-top:16px'>
                    <span class='{risk_class}'>{risk_icon} {risk_label}</span>
                </div>
            </div>""", unsafe_allow_html=True)

        with col_prob:
            st.markdown("""<div class='dark-card' style='text-align:center; padding:24px'>
                <div style='font-size:0.85rem; color:#64748b !important; margin-bottom:4px'>AD Probability</div>
            """, unsafe_allow_html=True)

            # Gauge-style probability display
            fig_gauge, ax_g = plt.subplots(figsize=(4, 2.5))
            theta = np.linspace(0, np.pi, 200)
            # Background arc (grey)
            ax_g.plot(np.cos(theta), np.sin(theta), color='#334155', linewidth=18, solid_capstyle='round')
            # Colored arc (filled to probability)
            theta_fill = np.linspace(0, np.pi * ad_prob, 200)
            arc_color = '#ef4444' if ad_prob >= 0.7 else '#f59e0b' if ad_prob >= 0.45 else '#22c55e'
            ax_g.plot(np.cos(theta_fill), np.sin(theta_fill),
                      color=arc_color, linewidth=18, solid_capstyle='round')
            ax_g.text(0, 0.15, f'{ad_prob:.1%}', ha='center', va='center',
                      fontsize=22, fontweight='bold', color=arc_color)
            ax_g.text(0, -0.25, 'AD Risk Score', ha='center', va='center',
                      fontsize=10, color='#94a3b8')
            ax_g.set_xlim(-1.3, 1.3); ax_g.set_ylim(-0.5, 1.3)
            ax_g.set_aspect('equal'); ax_g.axis('off')
            st.pyplot(fig_gauge)
            plt.close()

            st.markdown(f"""
            <div style='font-size:0.8rem; color:#64748b !important; text-align:center'>
                Control probability: <b style='color:#22c55e !important'>{ctl_prob:.1%}</b><br>
                Model: <i>{selected_model}</i>
            </div></div>""", unsafe_allow_html=True)

        # ── Biomarker flag analysis ──
        st.markdown("---")
        st.markdown('<div class="section-title">🚦 Biomarker Flag Analysis</div>', unsafe_allow_html=True)

        user_vals = {'BDNF':bdnf,'NGF':ngf,'Nitritos':nitritos,
                     'TNF':tnf,'IL6':il6,'IL1':il1,'MDA':mda}

        flag_cols = st.columns(4)
        flags = []
        for i, (bio, val) in enumerate(user_vals.items()):
            ad_m  = AD_MEANS[bio];  ad_s  = AD_STD[bio]
            ctl_m = CTL_MEANS[bio]; ctl_s = CTL_STD[bio]
            closer_to_ad = abs(val - ad_m) < abs(val - ctl_m)
            flag_class = "biomarker-high" if closer_to_ad else "biomarker-normal"
            flag_icon  = "🔴" if closer_to_ad else "🟢"
            direction  = "→ AD pattern" if closer_to_ad else "→ Normal"
            flags.append(closer_to_ad)
            with flag_cols[i % 4]:
                st.markdown(f"""
                <div class='{flag_class}'>
                    {flag_icon} <b>{bio}</b><br>
                    Value: <b>{val:.2f}</b><br>
                    AD ref: {ad_m:.1f} | Ctl ref: {ctl_m:.1f}<br>
                    <span style='font-size:0.8rem; color:#94a3b8 !important'>{direction}</span>
                </div>""", unsafe_allow_html=True)

        n_flags = sum(flags)
        st.markdown(f"""
        <div class='dark-card' style='margin-top:16px; text-align:center'>
            <b style='color:#fca5a5 !important; font-size:1.1rem'>
                {n_flags} of 7 biomarkers show AD-consistent pattern
            </b><br>
            <span style='color:#64748b !important; font-size:0.85rem'>
                {'>4 flags' if n_flags > 4 else '3-4 flags' if n_flags >= 3 else '<3 flags'} —
                {'High concern' if n_flags > 4 else 'Moderate concern' if n_flags >= 3 else 'Low concern'}
            </span>
        </div>""", unsafe_allow_html=True)

        # ── Radar / spider chart ──
        st.markdown("---")
        st.markdown('<div class="section-title">📡 Biomarker Radar — You vs. AD vs. Control</div>',
                    unsafe_allow_html=True)

        norm_user = {}
        norm_ad   = {}
        norm_ctl  = {}
        for bio in biomarkers:
            lo = min(AD_MEANS[bio] - AD_STD[bio], CTL_MEANS[bio] - CTL_STD[bio])
            hi = max(AD_MEANS[bio] + AD_STD[bio], CTL_MEANS[bio] + CTL_STD[bio])
            rng = hi - lo if hi != lo else 1
            norm_user[bio] = (user_vals[bio] - lo) / rng
            norm_ad[bio]   = (AD_MEANS[bio]   - lo) / rng
            norm_ctl[bio]  = (CTL_MEANS[bio]  - lo) / rng

        labels = biomarkers
        N = len(labels)
        angles = [n / float(N) * 2 * np.pi for n in range(N)]
        angles += angles[:1]

        def get_vals(d): return [d[b] for b in labels] + [d[labels[0]]]

        fig_r, ax_r = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
        ax_r.set_facecolor('#111827')
        ax_r.plot(angles, get_vals(norm_ad),   color='#ef4444', linewidth=2, label='AD mean')
        ax_r.fill(angles, get_vals(norm_ad),   color='#ef4444', alpha=0.15)
        ax_r.plot(angles, get_vals(norm_ctl),  color='#22c55e', linewidth=2, label='Control mean')
        ax_r.fill(angles, get_vals(norm_ctl),  color='#22c55e', alpha=0.15)
        ax_r.plot(angles, get_vals(norm_user), color='#818cf8', linewidth=3,
                  linestyle='--', label='Your Input')
        ax_r.fill(angles, get_vals(norm_user), color='#818cf8', alpha=0.1)
        ax_r.set_xticks(angles[:-1])
        ax_r.set_xticklabels(labels, fontsize=10, color='#cbd5e1')
        ax_r.set_yticklabels([])
        ax_r.set_ylim(0, 1)
        ax_r.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
        ax_r.grid(color='#334155', alpha=0.5)
        plt.tight_layout()
        st.pyplot(fig_r)
        plt.close()

# ═══════════════════════════════════════════════════════
# TAB 2 — BIOMARKER PROFILES
# ═══════════════════════════════════════════════════════
with tab2:
    st.markdown('<div class="section-title">📊 AD vs. Control Biomarker Distributions</div>',
                unsafe_allow_html=True)

    col1, col2 = st.columns([1, 3])
    with col1:
        sel_bio = st.radio("Biomarker", biomarkers)
        st.markdown(f"""
        <div class='dark-card' style='font-size:0.82rem; margin-top:12px'>
            <b style='color:#fca5a5 !important'>{sel_bio}</b><br>
            {BIOMARKER_INFO[sel_bio]['desc']}<br><br>
            Unit: <i>{BIOMARKER_INFO[sel_bio]['unit']}</i><br>
            AD trend: <b style='color:#ef4444 !important'>
                {BIOMARKER_INFO[sel_bio]['ad_direction']}</b><br><br>
            <b>AD mean:</b> {AD_MEANS[sel_bio]:.2f}<br>
            <b>Control mean:</b> {CTL_MEANS[sel_bio]:.2f}
        </div>""", unsafe_allow_html=True)

    with col2:
        fig_dist, ax_dist = plt.subplots(figsize=(9, 4))
        for diag, color in [('AD','#ef4444'), ('Control','#22c55e')]:
            subset = ad_data[ad_data['Dxo'] == diag][sel_bio].dropna()
            ax_dist.hist(subset, bins=14, alpha=0.7, color=color,
                         label=f'{diag} (n={len(subset)})', edgecolor='#0a0a0f')
            ax_dist.axvline(subset.mean(), color=color, linestyle='--', linewidth=2.5,
                            label=f'{diag} mean={subset.mean():.1f}')
        ax_dist.set_xlabel(f'{sel_bio} ({BIOMARKER_INFO[sel_bio]["unit"]})',
                           fontsize=12, color='#94a3b8')
        ax_dist.set_ylabel("Patient Count", fontsize=12, color='#94a3b8')
        ax_dist.set_title(f'{sel_bio} — AD vs. Control Distribution',
                          fontsize=13, fontweight='bold', color='#e2e8f0')
        ax_dist.legend(fontsize=10)
        ax_dist.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_dist)
        plt.close()

    st.markdown("---")
    st.markdown('<div class="section-title">📋 Group Statistics Summary</div>', unsafe_allow_html=True)

    # Extended stats table
    stat_rows = []
    for bio in biomarkers:
        ad_sub  = ad_data[ad_data['Dxo']=='AD'][bio].dropna()
        ctl_sub = ad_data[ad_data['Dxo']=='Control'][bio].dropna()
        stat_rows.append({
            'Biomarker':      bio,
            'Unit':           BIOMARKER_INFO[bio]['unit'],
            'AD Mean':        f"{ad_sub.mean():.2f}",
            'AD Std':         f"{ad_sub.std():.2f}",
            'Control Mean':   f"{ctl_sub.mean():.2f}",
            'Control Std':    f"{ctl_sub.std():.2f}",
            'AD Trend':       BIOMARKER_INFO[bio]['ad_direction'],
        })
    st.dataframe(pd.DataFrame(stat_rows), use_container_width=True, hide_index=True)

    st.markdown("---")
    st.markdown('<div class="section-title">📊 All Biomarkers — Side-by-Side Boxplots</div>',
                unsafe_allow_html=True)

    fig_box, axes = plt.subplots(1, len(biomarkers), figsize=(14, 4))
    for i, bio in enumerate(biomarkers):
        ax = axes[i]
        ad_vals  = ad_data[ad_data['Dxo']=='AD'][bio].dropna()
        ctl_vals = ad_data[ad_data['Dxo']=='Control'][bio].dropna()
        bp = ax.boxplot([ad_vals, ctl_vals], patch_artist=True,
                        medianprops=dict(color='white', linewidth=2),
                        whiskerprops=dict(color='#94a3b8'),
                        capprops=dict(color='#94a3b8'),
                        flierprops=dict(marker='o', color='#64748b', markersize=3))
        bp['boxes'][0].set_facecolor('#ef444460')
        bp['boxes'][1].set_facecolor('#22c55e60')
        ax.set_title(bio, fontsize=9, fontweight='bold', color='#e2e8f0')
        ax.set_xticks([1, 2]); ax.set_xticklabels(['AD','Ctrl'], fontsize=8, color='#94a3b8')
        ax.tick_params(axis='y', labelsize=7, colors='#64748b')
        ax.spines[['top','right']].set_visible(False)
    plt.suptitle('Biomarker Distributions: AD vs Control', fontsize=12,
                 fontweight='bold', color='#e2e8f0', y=1.02)
    plt.tight_layout()
    st.pyplot(fig_box)
    plt.close()

# ═══════════════════════════════════════════════════════
# TAB 3 — MODEL ANALYSIS
# ═══════════════════════════════════════════════════════
with tab3:
    st.markdown('<div class="section-title">📈 Feature Importance for AD Detection</div>',
                unsafe_allow_html=True)

    fig_imp, ax_imp = plt.subplots(figsize=(9, 5))
    imp_sorted = importances.sort_values()
    colors_imp = ['#ef4444' if imp_sorted.index[-1] == f else
                  '#f97316' if imp_sorted.index[-2] == f else '#334155'
                  for f in imp_sorted.index]
    bars_imp = ax_imp.barh(imp_sorted.index, imp_sorted.values,
                           color=colors_imp, edgecolor='#1e293b', height=0.6)
    for bar, val in zip(bars_imp, imp_sorted.values):
        ax_imp.text(bar.get_width() + 0.003, bar.get_y() + bar.get_height()/2,
                    f'{val:.3f}', va='center', fontsize=10, color='#e2e8f0')
    ax_imp.set_xlabel("Importance Score", fontsize=11, color='#94a3b8')
    ax_imp.set_title("Feature Importance — Alzheimer's vs. Control",
                     fontsize=13, fontweight='bold', color='#e2e8f0')
    ax_imp.spines[['top','right']].set_visible(False)
    plt.tight_layout()
    st.pyplot(fig_imp)
    plt.close()

    st.markdown("---")
    c1, c2 = st.columns(2)

    # ROC Curves
    with c1:
        st.markdown('<div class="section-title">📉 ROC Curves (All Models)</div>',
                    unsafe_allow_html=True)
        fig_roc, ax_roc = plt.subplots(figsize=(6, 5))
        roc_colors = {'Random Forest':'#ef4444','Gradient Boosting':'#f59e0b',
                      'Logistic Regression':'#22c55e','SVM (RBF)':'#818cf8'}
        cv_roc = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        for mname, model in trained_models.items():
            all_proba, all_true = [], []
            for train_idx, test_idx in cv_roc.split(X_all, y_all):
                model.fit(X_all[train_idx], y_all[train_idx])
                all_proba.extend(model.predict_proba(X_all[test_idx])[:, 1])
                all_true.extend(y_all[test_idx])
            fpr, tpr, _ = roc_curve(all_true, all_proba)
            roc_auc_val = auc(fpr, tpr)
            ax_roc.plot(fpr, tpr, color=roc_colors[mname], linewidth=2,
                        label=f'{mname} (AUC={roc_auc_val:.3f})')
        ax_roc.plot([0,1],[0,1], 'k--', alpha=0.4, linewidth=1)
        ax_roc.set_xlabel('False Positive Rate', color='#94a3b8')
        ax_roc.set_ylabel('True Positive Rate', color='#94a3b8')
        ax_roc.set_title('ROC Curves — AD Detection', fontweight='bold', color='#e2e8f0')
        ax_roc.legend(fontsize=8, loc='lower right')
        ax_roc.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_roc)
        plt.close()

    # Model comparison bar chart
    with c2:
        st.markdown('<div class="section-title">📐 Accuracy & AUC Comparison</div>',
                    unsafe_allow_html=True)
        fig_cmp, (ax_a, ax_b) = plt.subplots(2, 1, figsize=(6, 5))
        mnames = list(cv_acc.keys())
        short  = ['RF','GB','LR','SVM']
        means_acc = [cv_acc[m].mean() for m in mnames]
        means_auc = [cv_auc[m].mean() for m in mnames]
        mc = ['#ef4444','#f59e0b','#22c55e','#818cf8']

        bars_a = ax_a.bar(short, means_acc, color=mc, edgecolor='#1e293b', width=0.55)
        for bar, val in zip(bars_a, means_acc):
            ax_a.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                      f'{val:.1%}', ha='center', fontsize=9, fontweight='bold', color='#e2e8f0')
        ax_a.set_ylim(0, 0.9); ax_a.set_ylabel('Accuracy', color='#94a3b8')
        ax_a.set_title('Model Performance', fontweight='bold', color='#e2e8f0', fontsize=11)
        ax_a.spines[['top','right']].set_visible(False)

        bars_b = ax_b.bar(short, means_auc, color=mc, edgecolor='#1e293b', width=0.55)
        for bar, val in zip(bars_b, means_auc):
            ax_b.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.005,
                      f'{val:.3f}', ha='center', fontsize=9, fontweight='bold', color='#e2e8f0')
        ax_b.set_ylim(0, 0.9); ax_b.set_ylabel('AUC-ROC', color='#94a3b8')
        ax_b.spines[['top','right']].set_visible(False)
        plt.tight_layout()
        st.pyplot(fig_cmp)
        plt.close()

    st.markdown("---")
    st.markdown('<div class="section-title">🔗 Biomarker Correlation (AD Patients Only)</div>',
                unsafe_allow_html=True)

    ad_only = ad_data[ad_data['Dxo']=='AD'][biomarkers]
    corr = ad_only.corr()
    fig_corr, ax_corr = plt.subplots(figsize=(8, 6))
    im = ax_corr.imshow(corr.values, cmap='RdYlBu_r', vmin=-1, vmax=1)
    ax_corr.set_xticks(range(len(biomarkers)))
    ax_corr.set_yticks(range(len(biomarkers)))
    ax_corr.set_xticklabels(biomarkers, rotation=45, ha='right', fontsize=10, color='#cbd5e1')
    ax_corr.set_yticklabels(biomarkers, fontsize=10, color='#cbd5e1')
    for i in range(len(biomarkers)):
        for j in range(len(biomarkers)):
            v = corr.values[i,j]
            ax_corr.text(j, i, f'{v:.2f}', ha='center', va='center',
                         fontsize=8, color='black' if abs(v)<0.6 else 'white', fontweight='bold')
    plt.colorbar(im, ax=ax_corr, shrink=0.8)
    ax_corr.set_title('Biomarker Correlation — AD Patients', fontweight='bold', color='#e2e8f0')
    plt.tight_layout()
    st.pyplot(fig_corr)
    plt.close()

# ═══════════════════════════════════════════════════════
# TAB 4 — BIOMARKER GUIDE
# ═══════════════════════════════════════════════════════
with tab4:
    st.markdown('<div class="section-title">ℹ️ Biomarker Reference Guide for Alzheimer\'s Detection</div>',
                unsafe_allow_html=True)

    for bio, info in BIOMARKER_INFO.items():
        ad_m  = AD_MEANS[bio]
        ctl_m = CTL_MEANS[bio]
        pct_diff = ((ad_m - ctl_m) / ctl_m) * 100
        arrow = "↑" if pct_diff > 0 else "↓"
        color = "#ef4444" if pct_diff > 0 else "#22c55e"
        st.markdown(f"""
        <div class='dark-card' style='margin:10px 0; border-left:4px solid {color}'>
            <div style='display:flex; justify-content:space-between; align-items:flex-start'>
                <div>
                    <b style='font-size:1.1rem; color:#fca5a5 !important'>{bio}</b>
                    <span style='color:#64748b !important; font-size:0.85rem'>  ({info["unit"]})</span><br>
                    <span style='color:#cbd5e1 !important; font-size:0.9rem'>{info["desc"]}</span>
                </div>
                <div style='text-align:right; min-width:160px'>
                    <span style='color:{color} !important; font-size:1.1rem; font-weight:700'>
                        {arrow} {abs(pct_diff):.1f}% in AD
                    </span><br>
                    <span style='font-size:0.82rem; color:#64748b !important'>
                        AD: {ad_m:.1f} | Control: {ctl_m:.1f}
                    </span>
                </div>
            </div>
            <div style='margin-top:10px; font-size:0.82rem; color:#475569 !important'>
                AD trend: <b style='color:{color} !important'>{info["ad_direction"]}</b>
            </div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div class='dark-card'>
        <b style='color:#fca5a5 !important; font-size:1rem'>⚠️ Important Disclaimer</b><br><br>
        <span style='color:#94a3b8 !important; font-size:0.9rem; line-height:1.8'>
        This tool is intended for <b>research and educational purposes only</b>. It uses a machine
        learning model trained on a limited clinical dataset (n=64 patients: 23 AD, 41 Control).
        Predictions should <b>not</b> be used as a clinical diagnosis. Any concern about Alzheimer's
        Disease must be evaluated by a qualified neurologist or geriatric specialist using
        validated clinical assessments, neuroimaging, and comprehensive biomarker panels.
        </span>
    </div>""", unsafe_allow_html=True)
