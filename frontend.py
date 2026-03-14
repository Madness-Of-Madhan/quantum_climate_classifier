"""
Streamlit frontend — Quantum Climate Classifier
Premium dark sci-fi UI with comparison module and optimal prediction display.
"""

import streamlit as st
import requests
import json

# ── Page config ────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Quantum Climate Classifier",
    page_icon="⚛️",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ─────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Share+Tech+Mono&family=Exo+2:wght@300;400;600;700;900&display=swap');

/* ── Base ── */
html, body, [class*="css"] {
    font-family: 'Exo 2', sans-serif;
    background-color: #030a12;
    color: #c8dff0;
}

.stApp {
    background: radial-gradient(ellipse at 20% 0%, #091e35 0%, #030a12 60%),
                radial-gradient(ellipse at 80% 100%, #0d1f12 0%, transparent 60%);
    min-height: 100vh;
}

/* ── Header ── */
.hero-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
    position: relative;
}
.hero-header h1 {
    font-family: 'Exo 2', sans-serif;
    font-weight: 900;
    font-size: 2.8rem;
    letter-spacing: 0.12em;
    text-transform: uppercase;
    background: linear-gradient(135deg, #00d4ff 0%, #7b61ff 50%, #00ff9d 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin: 0;
    line-height: 1.1;
}
.hero-header .subtitle {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.78rem;
    color: #3a7fa0;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    margin-top: 0.4rem;
}
.scanline {
    height: 1px;
    background: linear-gradient(90deg, transparent, #00d4ff44, #7b61ff88, #00d4ff44, transparent);
    margin: 1.5rem auto;
    max-width: 600px;
}

/* ── Input panel ── */
.input-panel {
    background: linear-gradient(135deg, #0a1929 0%, #0d2137 100%);
    border: 1px solid #1a3a5c;
    border-radius: 12px;
    padding: 1.5rem;
    margin-bottom: 1.2rem;
    position: relative;
    overflow: hidden;
}
.input-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 2px;
    background: linear-gradient(90deg, #00d4ff, #7b61ff, #00ff9d);
}
.panel-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    color: #00d4ff;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}

/* ── Streamlit inputs override ── */
.stNumberInput label, .stCheckbox label {
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.72rem !important;
    color: #5a9fc0 !important;
    letter-spacing: 0.1em !important;
    text-transform: uppercase !important;
}
.stNumberInput input {
    background: #061422 !important;
    border: 1px solid #1a3a5c !important;
    border-radius: 6px !important;
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 1rem !important;
}
.stNumberInput input:focus {
    border-color: #7b61ff !important;
    box-shadow: 0 0 0 2px #7b61ff33 !important;
}

/* ── Predict button ── */
.stButton > button {
    width: 100%;
    background: linear-gradient(135deg, #0d3a5c 0%, #1a1a4e 100%) !important;
    border: 1px solid #00d4ff !important;
    color: #00d4ff !important;
    font-family: 'Share Tech Mono', monospace !important;
    font-size: 0.9rem !important;
    letter-spacing: 0.25em !important;
    text-transform: uppercase !important;
    padding: 0.8rem 2rem !important;
    border-radius: 8px !important;
    transition: all 0.3s !important;
    position: relative !important;
    overflow: hidden !important;
}
.stButton > button:hover {
    background: linear-gradient(135deg, #1a5a8c 0%, #2a2a7e 100%) !important;
    box-shadow: 0 0 20px #00d4ff44, 0 0 40px #7b61ff22 !important;
    transform: translateY(-1px) !important;
}

/* ── Model cards ── */
.model-card {
    background: linear-gradient(135deg, #0a1929 0%, #0d2137 100%);
    border: 1px solid #1a3a5c;
    border-radius: 12px;
    padding: 1.2rem 1.4rem;
    position: relative;
    overflow: hidden;
    height: 100%;
    transition: transform 0.2s, box-shadow 0.2s;
}
.model-card:hover {
    transform: translateY(-2px);
    box-shadow: 0 8px 30px #00d4ff22;
}
.model-card .accent-bar {
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
}
.card-rf   .accent-bar { background: linear-gradient(90deg, #00c853, #64dd17); }
.card-xgb  .accent-bar { background: linear-gradient(90deg, #ff6d00, #ffd600); }
.card-qsvm .accent-bar { background: linear-gradient(90deg, #7b61ff, #00d4ff); }

.card-model-name {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.3em;
    text-transform: uppercase;
    margin-bottom: 0.4rem;
}
.card-rf   .card-model-name { color: #64dd17; }
.card-xgb  .card-model-name { color: #ffd600; }
.card-qsvm .card-model-name { color: #7b61ff; }

.card-prediction {
    font-family: 'Exo 2', sans-serif;
    font-weight: 700;
    font-size: 1.6rem;
    color: #ffffff;
    margin: 0.2rem 0;
}
.card-confidence {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.78rem;
    margin-bottom: 0.8rem;
}
.card-rf   .card-confidence { color: #64dd17; }
.card-xgb  .card-confidence { color: #ffd600; }
.card-qsvm .card-confidence { color: #7b61ff; }

/* Confidence bar */
.conf-bar-bg {
    background: #061422;
    border-radius: 4px;
    height: 5px;
    overflow: hidden;
    margin-bottom: 0.8rem;
}
.conf-bar-fill { height: 100%; border-radius: 4px; transition: width 0.8s ease; }
.card-rf   .conf-bar-fill { background: linear-gradient(90deg, #00c853, #64dd17); }
.card-xgb  .conf-bar-fill { background: linear-gradient(90deg, #ff6d00, #ffd600); }
.card-qsvm .conf-bar-fill { background: linear-gradient(90deg, #7b61ff, #00d4ff); }

/* Prob rows */
.prob-row {
    display: flex;
    justify-content: space-between;
    align-items: center;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    padding: 0.15rem 0;
    color: #3a7fa0;
}
.prob-row.highlight { color: #c8dff0; font-weight: bold; }
.prob-val { color: #5a9fc0; }
.prob-row.highlight .prob-val { color: #00d4ff; }

/* ── Optimal result panel ── */
.optimal-panel {
    background: linear-gradient(135deg, #06111e 0%, #0a0a2e 100%);
    border: 1px solid #7b61ff;
    border-radius: 16px;
    padding: 2rem 2.5rem;
    position: relative;
    overflow: hidden;
    margin: 1.5rem 0;
    box-shadow: 0 0 40px #7b61ff22, inset 0 0 60px #7b61ff08;
}
.optimal-panel::before {
    content: '';
    position: absolute;
    top: 0; left: 0; right: 0;
    height: 3px;
    background: linear-gradient(90deg, #00d4ff, #7b61ff, #00ff9d, #7b61ff, #00d4ff);
    background-size: 200% 100%;
    animation: shimmer 3s linear infinite;
}
@keyframes shimmer {
    0%   { background-position: 200% 0; }
    100% { background-position: -200% 0; }
}
.optimal-tag {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.4em;
    text-transform: uppercase;
    color: #7b61ff;
    margin-bottom: 0.5rem;
}
.optimal-class {
    font-family: 'Exo 2', sans-serif;
    font-weight: 900;
    font-size: 3.2rem;
    letter-spacing: 0.05em;
    background: linear-gradient(135deg, #ffffff 0%, #00d4ff 100%);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    line-height: 1;
    margin-bottom: 0.3rem;
}
.optimal-badge {
    display: inline-block;
    padding: 0.2rem 0.8rem;
    border-radius: 20px;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.2em;
    text-transform: uppercase;
    margin-bottom: 1rem;
}
.badge-unanimous { background: #00ff9d22; color: #00ff9d; border: 1px solid #00ff9d44; }
.badge-majority  { background: #ffd60022; color: #ffd600; border: 1px solid #ffd60044; }
.badge-split     { background: #ff6b6b22; color: #ff6b6b; border: 1px solid #ff6b6b44; }

.reasoning-box {
    background: #030a12;
    border: 1px solid #1a3a5c;
    border-radius: 8px;
    padding: 0.8rem 1rem;
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.7rem;
    color: #5a9fc0;
    line-height: 1.6;
    margin-top: 0.8rem;
}

/* ── Vote weights chart ── */
.vote-section {
    margin-top: 1.2rem;
}
.vote-label {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.62rem;
    letter-spacing: 0.25em;
    text-transform: uppercase;
    color: #3a7fa0;
    margin-bottom: 0.6rem;
}
.vote-row {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 0.4rem;
}
.vote-zone {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    color: #5a9fc0;
    width: 100px;
    flex-shrink: 0;
}
.vote-bar-bg {
    flex: 1;
    background: #061422;
    border-radius: 3px;
    height: 6px;
    overflow: hidden;
}
.vote-bar-fill {
    height: 100%;
    border-radius: 3px;
    background: linear-gradient(90deg, #7b61ff, #00d4ff);
}
.vote-bar-fill.winner { background: linear-gradient(90deg, #00ff9d, #00d4ff); }
.vote-pct {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.65rem;
    color: #3a7fa0;
    width: 40px;
    text-align: right;
    flex-shrink: 0;
}

/* ── Agreement indicator ── */
.agreement-row {
    display: flex;
    gap: 0.5rem;
    margin-bottom: 1rem;
    align-items: center;
}
.agree-dot {
    width: 10px; height: 10px;
    border-radius: 50%;
    flex-shrink: 0;
}
.agree-dot.agree  { background: #00ff9d; box-shadow: 0 0 6px #00ff9d; }
.agree-dot.differ { background: #ff6b6b; box-shadow: 0 0 6px #ff6b6b; }
.agree-text {
    font-family: 'Share Tech Mono', monospace;
    font-size: 0.68rem;
    color: #5a9fc0;
}

/* ── Climate zone icons ── */
.zone-icon { font-size: 2.2rem; margin-bottom: 0.2rem; display: block; }

/* ── Section separator ── */
.sep {
    height: 1px;
    background: linear-gradient(90deg, transparent, #1a3a5c, transparent);
    margin: 1.5rem 0;
}

/* ── Spinner override ── */
.stSpinner > div { border-top-color: #00d4ff !important; }

/* Hide streamlit branding */
#MainMenu, footer, header { visibility: hidden; }
</style>
""", unsafe_allow_html=True)

# ── Climate metadata ───────────────────────────────────────────────────────────
CLIMATE_META = {
    "Tropical":    {"icon": "🌴", "color": "#00c853", "desc": "Hot & humid year-round"},
    "Arid":        {"icon": "🏜️", "color": "#ffd600", "desc": "Hot & dry, minimal rainfall"},
    "Temperate":   {"icon": "🌿", "color": "#00bcd4", "desc": "Mild seasons, moderate rain"},
    "Continental": {"icon": "🌲", "color": "#ff9800", "desc": "Cold winters, warm summers"},
    "Polar":       {"icon": "🧊", "color": "#7b61ff", "desc": "Extremely cold year-round"},
}

# ── Header ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
    <h1>⚛ Quantum Climate Classifier</h1>
    <div class="subtitle">Random Forest · XGBoost · Quantum-SVM · Weighted Consensus Engine</div>
</div>
<div class="scanline"></div>
""", unsafe_allow_html=True)

# ── Input section ──────────────────────────────────────────────────────────────
st.markdown('<div class="panel-label">▸ Climate Input Parameters</div>', unsafe_allow_html=True)

col1, col2, col3, col4 = st.columns(4)
with col1:
    T2M  = st.number_input("🌡 Temperature (°C)",      value=20.0, min_value=-60.0, max_value=60.0,  step=0.1)
    RH   = st.number_input("💧 Relative Humidity (%)", value=65.0, min_value=0.0,   max_value=100.0, step=0.5)
with col2:
    PREC = st.number_input("🌧 Precipitation (mm/day)", value=2.0, min_value=0.0, max_value=50.0, step=0.1)
    WS   = st.number_input("🌬 Wind Speed (m/s)",        value=4.0, min_value=0.0, max_value=30.0, step=0.1)
with col3:
    use_optional = st.checkbox("Advanced inputs", value=False)
    T_RANGE  = st.number_input("🌡 Diurnal Range (°C)", value=10.0, min_value=0.0, max_value=50.0, step=0.1,
                               disabled=not use_optional)
    SUNSHINE = st.number_input("☀️ Sunshine Hours/day", value=6.0, min_value=0.0, max_value=24.0, step=0.1,
                               disabled=not use_optional)
with col4:
    SOIL_M = st.number_input("🌱 Soil Moisture (0–1)", value=0.25, min_value=0.0, max_value=1.0, step=0.01,
                             disabled=not use_optional)
    st.markdown("<br>", unsafe_allow_html=True)
    predict_btn = st.button("⚡ CLASSIFY CLIMATE", use_container_width=True)

st.markdown('<div class="sep"></div>', unsafe_allow_html=True)

# ── Quick presets ──────────────────────────────────────────────────────────────
with st.expander("📡 Sample Locations"):
    pcols = st.columns(6)
    presets = [
        ("Chennai 🇮🇳", 28.5, 5.2, 79, 3.1),
        ("Dubai 🇦🇪",   33.0, 0.2, 50, 4.5),
        ("London 🇬🇧",  12.0, 2.8, 70, 4.8),
        ("Moscow 🇷🇺",   1.5, 1.8, 61, 4.2),
        ("Resolute 🇨🇦",-18.0,0.3, 73, 6.8),
        ("Manaus 🇧🇷",  26.7, 8.5, 85, 2.5),
    ]
    for col, (name, t, p, r, w) in zip(pcols, presets):
        col.caption(f"**{name}**")
        col.caption(f"T={t}°C P={p} RH={r}% WS={w}")

# ── Prediction logic ───────────────────────────────────────────────────────────
if predict_btn:
    payload = {"T2M": T2M, "PREC": PREC, "RH": RH, "WS": WS}
    if use_optional:
        payload.update({"T_RANGE": T_RANGE, "SUNSHINE": SUNSHINE, "SOIL_M": SOIL_M})

    with st.spinner("Running quantum & classical models…"):
        try:
            resp = requests.post("http://127.0.0.1:5000/predict", json=payload, timeout=180)
        except requests.exceptions.ConnectionError:
            st.error("❌ Cannot reach backend. Start `python app.py` in a separate terminal.")
            st.stop()

    if resp.status_code != 200:
        st.error(f"Backend error ({resp.status_code}): {resp.text[:300]}")
        st.stop()

    data = resp.json()
    rf   = data["RandomForest"]
    xgb  = data["XGBoost"]
    qsvm = data["QuantumSVM"]
    cmp  = data["comparison"]

    # ── OPTIMAL RESULT ────────────────────────────────────────────────────────
    opt       = cmp["optimal_prediction"]
    agreement = cmp["agreement"]
    meta      = CLIMATE_META.get(opt, {"icon": "🌍", "color": "#00d4ff", "desc": ""})

    badge_class = {"unanimous": "badge-unanimous", "majority": "badge-majority",
                   "split": "badge-split"}.get(agreement, "badge-majority")
    badge_text  = {"unanimous": "✦ UNANIMOUS CONSENSUS",
                   "majority":  "◈ MAJORITY VOTE",
                   "split":     "◇ WEIGHTED TIEBREAK"}.get(agreement, "◈ MAJORITY VOTE")

    # Agreement dots
    models_list = ["RandomForest", "XGBoost", "QuantumSVM"]
    dots_html = ""
    for m in models_list:
        pred = data[m]["prediction"]
        cls  = "agree" if pred == opt else "differ"
        dots_html += f'<div class="agree-dot {cls}"></div>'

    # Vote weights bar chart
    total_w    = sum(cmp["vote_weights"].values())
    vote_html  = ""
    for zone, w in sorted(cmp["vote_weights"].items(), key=lambda x: -x[1]):
        pct     = w / total_w if total_w > 0 else 0
        is_win  = "winner" if zone == opt else ""
        z_meta  = CLIMATE_META.get(zone, {"icon": "🌍"})
        vote_html += f"""
        <div class="vote-row">
            <div class="vote-zone">{z_meta['icon']} {zone}</div>
            <div class="vote-bar-bg"><div class="vote-bar-fill {is_win}" style="width:{pct*100:.1f}%"></div></div>
            <div class="vote-pct">{pct*100:.0f}%</div>
        </div>"""

    opt_col, detail_col = st.columns([1, 1])

    with opt_col:
        st.markdown(f"""
        <div class="optimal-panel">
            <div class="optimal-tag">▸ Optimal Prediction</div>
            <div class="zone-icon">{meta['icon']}</div>
            <div class="optimal-class">{opt}</div>
            <span class="optimal-badge {badge_class}">{badge_text}</span>
            <div class="agreement-row">
                {dots_html}
                <div class="agree-text">&nbsp;RF · XGBoost · QSVM</div>
            </div>
            <div style="font-family:'Share Tech Mono',monospace;font-size:0.72rem;color:#5a9fc0;margin-bottom:0.5rem;">
                {meta['desc']}
            </div>
            <div class="vote-section">
                <div class="vote-label">▸ Vote Weight Distribution</div>
                {vote_html}
            </div>
            <div class="reasoning-box">{cmp['reasoning']}</div>
        </div>
        """, unsafe_allow_html=True)

    with detail_col:
        # ── Model cards ──────────────────────────────────────────────────────
        st.markdown('<div class="panel-label">▸ Individual Model Results</div>', unsafe_allow_html=True)

        card_configs = [
            ("RandomForest", rf,  "card-rf",   "🌲 Random Forest"),
            ("XGBoost",      xgb, "card-xgb",  "⚡ XGBoost"),
            ("QuantumSVM",   qsvm,"card-qsvm", "⚛️ Quantum SVM"),
        ]

        for model_key, res, card_cls, title in card_configs:
            pred      = res["prediction"]
            conf      = res["confidence"]
            probs     = res.get("probabilities", {})
            acc       = cmp["model_details"][model_key]["accuracy"]
            weight    = cmp["model_details"][model_key]["weight"]
            m_meta    = CLIMATE_META.get(pred, {"icon": "🌍"})
            match_opt = pred == opt

            # Probability rows (top 3)
            sorted_probs = sorted(probs.items(), key=lambda x: -x[1])[:5]
            prob_rows = ""
            for cls_name, prob in sorted_probs:
                hi = "highlight" if cls_name == pred else ""
                bar_w = int(prob * 80)
                prob_rows += f"""
                <div class="prob-row {hi}">
                    <span>{CLIMATE_META.get(cls_name,{}).get('icon','🌍')} {cls_name}</span>
                    <span class="prob-val">{prob*100:.1f}%</span>
                </div>"""

            match_icon = "✓" if match_opt else "✗"
            match_color = "#00ff9d" if match_opt else "#ff6b6b"

            st.markdown(f"""
            <div class="model-card {card_cls}" style="margin-bottom:0.8rem;">
                <div class="accent-bar"></div>
                <div style="display:flex;justify-content:space-between;align-items:flex-start;">
                    <div>
                        <div class="card-model-name">{title}</div>
                        <div class="card-prediction">{m_meta['icon']} {pred}</div>
                        <div class="card-confidence">Confidence: {conf*100:.1f}% &nbsp;·&nbsp; Acc: {acc*100:.1f}%</div>
                    </div>
                    <div style="text-align:right;font-family:'Share Tech Mono',monospace;font-size:0.65rem;">
                        <div style="color:{match_color};font-size:1.1rem;">{match_icon}</div>
                        <div style="color:#3a7fa0;">w={weight:.3f}</div>
                    </div>
                </div>
                <div class="conf-bar-bg">
                    <div class="conf-bar-fill" style="width:{conf*100:.1f}%"></div>
                </div>
                {prob_rows}
            </div>
            """, unsafe_allow_html=True)

    # ── Raw JSON expander ──────────────────────────────────────────────────────
    with st.expander("🔬 Raw API Response"):
        st.code(json.dumps(data, indent=2), language="json")

else:
    # ── Idle state ─────────────────────────────────────────────────────────────
    st.markdown("""
    <div style="text-align:center;padding:3rem 0;opacity:0.4;">
        <div style="font-size:3rem;margin-bottom:1rem;">⚛️</div>
        <div style="font-family:'Share Tech Mono',monospace;font-size:0.75rem;
                    letter-spacing:0.3em;color:#3a7fa0;text-transform:uppercase;">
            Enter climate parameters and click classify
        </div>
    </div>
    """, unsafe_allow_html=True)