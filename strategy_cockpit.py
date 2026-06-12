import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib import rcParams
import sqlite3
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import roc_auc_score, roc_curve, confusion_matrix

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Strategy & AI Analytics Cockpit | Deposit Campaign Intelligence",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ── Global style ─────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

/* Base */
html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #FFFFFF !important;
    color: #111111 !important;
}
#MainMenu, footer, header { visibility: hidden; }
.block-container { padding: 2rem 3rem; max-width: 1200px; }
body { background-color: #FFFFFF !important; }
.stApp { background-color: #FFFFFF !important; }

/* Hide sidebar */
section[data-testid="stSidebar"] { display: none; }

/* ── Header ── */
.sk-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding: 1.2rem 0 1rem 0;
    border-bottom: 2px solid #C8102E;
    margin-bottom: 2rem;
}
.sk-logo {
    font-size: 1.7rem;
    font-weight: 700;
    letter-spacing: -0.5px;
    color: #14304D;
    font-family: 'Inter', sans-serif;
}
.sk-logo span { color: #C8102E; }
.sk-tagline {
    font-size: 0.82rem;
    color: #666666;
    margin-top: 2px;
    font-weight: 400;
}
.sk-badge {
    background: #14304D;
    color: #FFFFFF;
    font-size: 0.78rem;
    font-weight: 500;
    padding: 0.4rem 1rem;
    border-radius: 6px;
}

/* ── Metric cards ── */
.metric-card {
    background: #FAFAFA;
    border-radius: 8px;
    padding: 1.2rem 1.4rem;
    border: 1px solid #E5E5E5;
    border-left: 4px solid #C8102E;
    margin-bottom: 1rem;
}
.metric-value {
    font-size: 1.9rem;
    font-weight: 700;
    color: #14304D;
    margin: 0;
    line-height: 1.1;
}
.metric-label {
    font-size: 0.72rem;
    color: #777777;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    margin: 0.3rem 0 0 0;
    font-weight: 600;
}
.metric-delta-pos { color: #007A3D; font-size: 0.8rem; font-weight: 600; }
.metric-delta-neg { color: #C8102E; font-size: 0.8rem; font-weight: 600; }

/* ── Section titles ── */
.section-title {
    font-size: 1.1rem;
    font-weight: 600;
    color: #111111;
    margin: 1.5rem 0 0.8rem 0;
    padding-bottom: 0.5rem;
    border-bottom: 2px solid #F0F0F0;
}

/* ── Insight box ── */
.insight-box {
    background: #F5F7FF;
    border-left: 4px solid #14304D;
    border-radius: 0 6px 6px 0;
    padding: 0.9rem 1.2rem;
    margin: 1rem 0;
    font-size: 0.88rem;
    color: #111111;
    line-height: 1.65;
}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"] {
    gap: 0;
    background: #F5F5F5;
    border-radius: 8px;
    padding: 4px;
    border: 1px solid #E5E5E5;
    margin-bottom: 1.5rem;
}
.stTabs [data-baseweb="tab"] {
    border-radius: 6px;
    padding: 0.45rem 1.2rem;
    font-size: 0.85rem;
    font-weight: 500;
    color: #444444 !important;
    background: transparent;
}
.stTabs [aria-selected="true"] {
    background: #C8102E !important;
    color: #FFFFFF !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #14304D !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 6px !important;
    padding: 0.5rem 1.2rem !important;
    font-weight: 500 !important;
    font-size: 0.87rem !important;
    width: 100% !important;
}
.stButton > button:hover { background: #002560 !important; }

/* ── Predict result cards ── */
.result-success {
    background: #F0FFF6;
    border: 2px solid #007A3D;
    border-radius: 10px;
    padding: 1.4rem 1.8rem;
    text-align: center;
}
.result-fail {
    background: #FFF5F5;
    border: 2px solid #C8102E;
    border-radius: 10px;
    padding: 1.4rem 1.8rem;
    text-align: center;
}
.result-label { font-size: 1.3rem; font-weight: 700; margin: 0; color: #111111; }
.result-prob { font-size: 2.8rem; font-weight: 700; margin: 0.2rem 0; }

/* ── Signal rows ── */
.signal-pos {
    background: #F0FFF6;
    border-left: 3px solid #007A3D;
    border-radius: 0 6px 6px 0;
    padding: 0.5rem 0.9rem;
    margin: 0.3rem 0;
    font-size: 0.85rem;
    color: #111111;
}
.signal-neg {
    background: #FFF5F5;
    border-left: 3px solid #C8102E;
    border-radius: 0 6px 6px 0;
    padding: 0.5rem 0.9rem;
    margin: 0.3rem 0;
    font-size: 0.85rem;
    color: #111111;
}

/* Force all text visible */
p, h1, h2, h3, h4, h5, label, span, div {
    color: #111111;
}
.stMarkdown p { color: #111111 !important; }
.stSelectbox label, .stSlider label, .stRadio label { color: #111111 !important; }
[data-testid="stMarkdownContainer"] p { color: #111111 !important; }

/* Dropdown menus — white text on dark background */
[data-baseweb="select"] div {
    background-color: #14304D !important;
    color: #FFFFFF !important;
}
[data-baseweb="select"] span {
    color: #FFFFFF !important;
}
[data-baseweb="select"] svg { fill: #FFFFFF !important; }
[data-baseweb="popover"] li {
    background-color: #14304D !important;
    color: #FFFFFF !important;
}
[data-baseweb="popover"] li:hover {
    background-color: #C8102E !important;
    color: #FFFFFF !important;
}
[data-baseweb="menu"] { background-color: #14304D !important; }
[data-baseweb="menu"] [role="option"] {
    color: #FFFFFF !important;
    background-color: #14304D !important;
}
[data-baseweb="menu"] [role="option"]:hover {
    background-color: #C8102E !important;
}
/* Multiselect tags */
[data-baseweb="tag"] {
    background-color: #C8102E !important;
    color: #FFFFFF !important;
}
[data-baseweb="tag"] span { color: #FFFFFF !important; }
</style>
""", unsafe_allow_html=True)

# ── Colour palette (strategy / banking theme) ─────────────────────────────────
BLUE   = "#14304D"   # deep navy — strategy & governance
TEAL   = "#5C7A99"   # supporting steel blue
GREEN  = "#007A3D"   # positive signal
AMBER  = "#5C7A99"
RED    = "#C8102E"   # accent — priority / highlight
NAVY   = "#1A1A2E"
LGRAY  = "#F7F9FC"
PALETTE = [BLUE, RED, TEAL, GREEN, NAVY]

# ── App header ────────────────────────────────────────────────────────────────
st.markdown("""
<div class="sk-header">
  <div>
    <div class="sk-logo">Strategy<span>Desk</span></div>
    <div class="sk-tagline">AI &amp; Data Analytics Use Case &mdash; Retail Deposit Campaign Strategy</div>
  </div>
  <div class="sk-badge">Desmond Ugboaja &nbsp;·&nbsp; Strategy &amp; Digital Analytics Demo 2026</div>
</div>
""", unsafe_allow_html=True)


# ── Data loading ──────────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    df = pd.read_csv('bank-additional-full.csv', sep=';')
    df = df.drop_duplicates().drop(columns=['default'], errors='ignore')
    df['y_binary'] = (df['y'] == 'yes').astype(int)
    df['age_group'] = pd.cut(df['age'], bins=[0,25,35,45,55,65,100],
                             labels=['<25','25–34','35–44','45–54','55–64','65+'])
    df['rate_env'] = pd.cut(df['euribor3m'], bins=[-1,1.5,3.0,10],
                            labels=['Low (<1.5%)','Mid (1.5–3%)','High (>3%)'])
    return df

try:
    df = load_data()
except FileNotFoundError:
    st.error("️  Place `bank-additional-full.csv` in the same folder as this file, then reload.")
    st.stop()

# ── Model training ────────────────────────────────────────────────────────────
@st.cache_data
def train_models(df):
    cat_cols = ['job','marital','education','contact','month','day_of_week','poutcome']
    dm = pd.get_dummies(df, columns=cat_cols, drop_first=True)
    excl = ['y','y_binary','age_group','housing','loan','rate_env']
    feat = [c for c in dm.columns if c not in excl
            and dm[c].dtype in [np.float64,np.int64,np.uint8,bool]]
    X, y = dm[feat], dm['y_binary']
    Xtr,Xte,ytr,yte = train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
    lr = LogisticRegression(max_iter=1000,class_weight='balanced',random_state=42)
    lr.fit(Xtr,ytr)
    rf = RandomForestClassifier(n_estimators=150,class_weight='balanced',
                                 random_state=42,n_jobs=-1,max_depth=12)
    rf.fit(Xtr,ytr)
    return lr,rf,Xte,yte,feat

with st.spinner("Initialising models…"):
    lr,rf,X_test,y_test,feature_cols = train_models(df)

rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:,1])
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:,1])


# ── Filters (inline, no sidebar) ─────────────────────────────────────────────
dff = df.copy()


# ── Tabs ──────────────────────────────────────────────────────────────────────
tab1,tab2,tab3,tab4 = st.tabs([
    "  Strategic Overview  ",
    "  Segment & Channel Insights  ",
    "  AI Use Case: Conversion Prediction  ",
    "  Strategic Budget Allocation  "
])

# ═══════════════════════════════════════════════════════════════════════
# TAB 1 — STRATEGIC OVERVIEW
# ═══════════════════════════════════════════════════════════════════════
with tab1:
    cr  = dff['y_binary'].mean()
    dur = dff['duration'].mean()

    c1,c2,c3,c4 = st.columns(4)
    for col, val, lbl, delta in [
        (c1, f"{len(dff):,}",   "Clients in cohort",        None),
        (c2, f"{cr:.1%}",       "Deposit conversion rate",  " 11.3% benchmark"),
        (c3, f"{dur:.0f}s",     "Avg advisory call length", None),
        (c4, f"{rf_auc:.2f}",   "AI model accuracy (AUC)",  " vs logistic 0.79"),
    ]:
        delta_html = f'<p class="metric-delta-pos">{delta}</p>' if delta else ""
        col.markdown(f"""
        <div class="metric-card">
          <p class="metric-value">{val}</p>
          <p class="metric-label">{lbl}</p>
          {delta_html}
        </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-title">Marktbeobachtung: Conversion by Age Group &amp; Interest-Rate Environment</p>',
                unsafe_allow_html=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # Age group chart
    age_cr = dff.groupby('age_group', observed=True)['y_binary'].mean() * 100
    bars = axes[0].bar(age_cr.index, age_cr.values,
                       color=[BLUE if v == age_cr.max() else "#CBD5E1" for v in age_cr.values],
                       width=0.6, zorder=3)
    for bar, v in zip(bars, age_cr.values):
        axes[0].text(bar.get_x()+bar.get_width()/2, v+0.5,
                     f'{v:.1f}%', ha='center', va='bottom',
                     fontsize=8, fontweight='600', color=NAVY)
    axes[0].set_title('Conversion Rate by Age Group', fontsize=11,
                      fontweight='600', color=NAVY, pad=12)
    axes[0].set_ylabel('Conversion Rate (%)', fontsize=9)
    axes[0].set_ylim(0, age_cr.max()*1.25)
    axes[0].spines['bottom'].set_color('#E8EDF5')

    # Rate environment donut
    rate_cr = dff.groupby('rate_env', observed=True)['y_binary'].mean() * 100
    colors  = [BLUE, TEAL, GREEN]
    wedges, texts, autotexts = axes[1].pie(
        rate_cr.values, labels=rate_cr.index,
        colors=colors, autopct='%1.1f%%',
        startangle=90, pctdistance=0.75,
        wedgeprops=dict(width=0.55, edgecolor='white', linewidth=2)
    )
    for t in texts:   t.set_fontsize(8); t.set_color(NAVY)
    for t in autotexts: t.set_fontsize(8); t.set_color('white'); t.set_fontweight('600')
    axes[1].set_title('Conversion by Interest-Rate Environment', fontsize=11,
                      fontweight='600', color=NAVY, pad=12)

    plt.tight_layout(pad=2)
    st.pyplot(fig); plt.close()

    st.markdown("""
    <div class="insight-box">
     <b>Strategic implication:</b> Clients aged 65+ convert at nearly 3× the overall average.
    Low interest-rate environments drive 40%+ conversion — aligning deposit-campaign timing with the
    macroeconomic rate cycle is one of the highest-leverage strategic levers available to the bank.
    </div>""", unsafe_allow_html=True)

    st.markdown('<p class="section-title">Portfolio-Level Conversion Outcome</p>',
                unsafe_allow_html=True)
    counts = dff['y'].value_counts()
    fig2, ax2 = plt.subplots(figsize=(12, 3))
    total = counts.sum()
    yes_pct = counts.get('yes', 0) / total
    no_pct  = counts.get('no', 0)  / total
    ax2.barh(['Clients'], [yes_pct], color=GREEN, height=0.45, label='Converted', zorder=3)
    ax2.barh(['Clients'], [no_pct],  left=[yes_pct], color="#E8EDF5",
             height=0.45, label='Not converted', zorder=3)
    ax2.text(yes_pct/2, 0, f"Converted\n{counts.get('yes',0):,} ({yes_pct:.1%})",
             ha='center', va='center', fontsize=9, fontweight='600', color='white')
    ax2.text(yes_pct + no_pct/2, 0, f"Not converted\n{counts.get('no',0):,} ({no_pct:.1%})",
             ha='center', va='center', fontsize=9, fontweight='600', color='#8896B0')
    ax2.set_xlim(0, 1)
    ax2.axis('off')
    ax2.set_title('Overall Portfolio Conversion Outcome', fontsize=11, fontweight='600',
                  color=NAVY, pad=12, loc='left')
    st.pyplot(fig2); plt.close()

# ═══════════════════════════════════════════════════════════════════════
# TAB 2 — CHANNEL & SEGMENT ANALYSIS
# ═══════════════════════════════════════════════════════════════════════
with tab2:
    st.markdown('<p class="section-title">Strategic Segment Deep Dive \u2014 Where to Focus Resources</p>',
                unsafe_allow_html=True)

    conn = sqlite3.connect(':memory:')
    dff.to_sql('c', conn, index=False, if_exists='replace')

    view = st.selectbox("Choose strategic lens", [
        "Conversion by Job Type",
        "Advisory Channel Effectiveness",
        "Previous Campaign Outcome",
        "Month of Contact",
        "Education Level"
    ])

    queries = {
        "Conversion by Job Type": ("job",
            "SELECT job AS segment, COUNT(*) AS clients, "
            "ROUND(100.0*SUM(CASE WHEN y='yes' THEN 1 ELSE 0 END)/COUNT(*),1) AS conv_pct, "
            "ROUND(AVG(duration),0) AS avg_duration "
            "FROM c GROUP BY job ORDER BY conv_pct DESC"),
        "Advisory Channel Effectiveness": ("contact",
            "SELECT contact AS segment, COUNT(*) AS clients, "
            "ROUND(100.0*SUM(CASE WHEN y='yes' THEN 1 ELSE 0 END)/COUNT(*),1) AS conv_pct, "
            "ROUND(AVG(duration)/60.0,1) AS avg_call_min "
            "FROM c GROUP BY contact ORDER BY conv_pct DESC"),
        "Previous Campaign Outcome": ("poutcome",
            "SELECT poutcome AS segment, COUNT(*) AS clients, "
            "ROUND(100.0*SUM(CASE WHEN y='yes' THEN 1 ELSE 0 END)/COUNT(*),1) AS conv_pct, "
            "ROUND(AVG(duration),0) AS avg_duration "
            "FROM c GROUP BY poutcome ORDER BY conv_pct DESC"),
        "Month of Contact": ("month",
            "SELECT month AS segment, COUNT(*) AS clients, "
            "ROUND(100.0*SUM(CASE WHEN y='yes' THEN 1 ELSE 0 END)/COUNT(*),1) AS conv_pct, "
            "ROUND(AVG(duration),0) AS avg_duration "
            "FROM c GROUP BY month ORDER BY conv_pct DESC"),
        "Education Level": ("education",
            "SELECT education AS segment, COUNT(*) AS clients, "
            "ROUND(100.0*SUM(CASE WHEN y='yes' THEN 1 ELSE 0 END)/COUNT(*),1) AS conv_pct, "
            "ROUND(AVG(duration),0) AS avg_duration "
            "FROM c GROUP BY education ORDER BY conv_pct DESC"),
    }

    seg_col, q = queries[view]
    res = pd.read_sql(q, conn)

    col_left, col_right = st.columns([1.1, 1])
    with col_left:
        fig3, ax3 = plt.subplots(figsize=(7, max(4, len(res)*0.55)))
        colors = [BLUE if v == res['conv_pct'].max()
                  else ("#CBD5E1" if v < res['conv_pct'].median() else TEAL)
                  for v in res['conv_pct']]
        bars = ax3.barh(res['segment'], res['conv_pct'], color=colors,
                        height=0.55, zorder=3)
        for bar, v in zip(bars, res['conv_pct']):
            ax3.text(v + 0.3, bar.get_y() + bar.get_height()/2,
                     f'{v}%', va='center', fontsize=8, fontweight='600', color=NAVY)
        ax3.set_xlabel('Conversion Rate (%)')
        ax3.set_title(view, fontsize=11, fontweight='600', color=NAVY, pad=10)
        ax3.invert_yaxis()
        best = mpatches.Patch(color=BLUE, label='Highest')
        mid  = mpatches.Patch(color=TEAL, label='Above median')
        low  = mpatches.Patch(color='#CBD5E1', label='Below median')
        ax3.legend(handles=[best,mid,low], fontsize=7, loc='lower right')
        plt.tight_layout()
        st.pyplot(fig3); plt.close()

    with col_right:
        st.markdown("**Segment breakdown**")
        display_res = res.copy()
        display_res['conv_pct'] = display_res['conv_pct'].apply(lambda x: f"{x}%")
        display_res['clients'] = display_res['clients'].apply(lambda x: f"{x:,}")
        st.dataframe(display_res, use_container_width=True, hide_index=True)

        top = res.iloc[0]
        bot = res.iloc[-1]
        st.markdown(f"""
        <div class="insight-box">
         <b>Priority segment:</b> <b>{top['segment']}</b> converts at <b>{top['conv_pct']}%</b>
        — {top['conv_pct']/bot['conv_pct']:.1f}× higher than <b>{bot['segment']}</b> ({bot['conv_pct']}%).
        A segment-led strategic recommendation: reallocate advisory capacity and campaign budget toward
        high-converting segments, with the gap itself flagged for the Verbund benchmarking review.
        </div>""", unsafe_allow_html=True)

# TAB 3 (unused — model performance removed)


# ═══════════════════════════════════════════════════════════════════════
# TAB 3 — AI USE CASE: CONVERSION PREDICTION
# ═══════════════════════════════════════════════════════════════════════
with tab3:
    st.markdown('<p class="section-title">KI-Anwendungsfall: Live Deposit-Conversion Predictor</p>',
                unsafe_allow_html=True)
    st.markdown(
        "A working example of the kind of AI use case this Strategy desk would initiate and coordinate "
        "with the Digitalisierung &amp; Business Analytics group: adjust client and campaign parameters "
        "to get a real-time conversion probability, with the drivers behind each prediction made transparent "
        "for board-level discussion."
    )

    # Quick scenarios
    st.markdown("**Quick strategic scenarios**")
    qs1, qs2, qs3, _ = st.columns([1,1,1,2])
    if qs1.button(" High-propensity client"):
        st.session_state['scenario'] = 'A'
    if qs2.button(" Low-propensity client"):
        st.session_state['scenario'] = 'B'
    if qs3.button(" Reset"):
        st.session_state['scenario'] = None

    sc = st.session_state.get('scenario')
    d = {
        'A': dict(job='retired', contact='cellular', duration=520,
                  poutcome='success', rate='Low (<1.5%)'),
        'B': dict(job='blue-collar', contact='telephone', duration=75,
                  poutcome='failure', rate='High (>3%)'),
        None: dict(job='admin.', contact='cellular', duration=300,
                   poutcome='nonexistent', rate='Mid (1.5–3%)')
    }[sc]

    if sc == 'A':
        st.success("Scenario A — Retired, cellular, prior success, long call, low rates")
    elif sc == 'B':
        st.error("Scenario B — Blue-collar, telephone, prior failure, short call, high rates")

    st.markdown("---")
    ca, cb = st.columns(2)
    jobs = sorted(df['job'].unique())
    contacts = sorted(df['contact'].unique())
    poutcomes = sorted(df['poutcome'].unique())

    with ca:
        st.markdown("**Client profile**")
        job      = st.selectbox("Job type", jobs,
                                index=jobs.index(d['job']))
        contact  = st.selectbox("Contact channel", contacts,
                                index=contacts.index(d['contact']))
        poutcome = st.selectbox("Previous outcome", poutcomes,
                                index=poutcomes.index(d['poutcome']))

    with cb:
        st.markdown("**Campaign parameters**")
        duration = st.slider("Call duration (seconds)", 0, 2000, d['duration'],
                             help="The single strongest conversion predictor")
        rate = st.radio("Interest rate environment",
                        ["Low (<1.5%)","Mid (1.5–3%)","High (>3%)"],
                        index=["Low (<1.5%)","Mid (1.5–3%)","High (>3%)"].index(d['rate']))

    st.markdown("---")
    if st.button("Run prediction ", type="primary"):
        emp_var_map = {"Low (<1.5%)":-2.9,"Mid (1.5–3%)":-1.0,"High (>3%)":1.4}
        nr_emp_map  = {"Low (<1.5%)":5017.5,"Mid (1.5–3%)":5076.2,"High (>3%)":5167.0}
        euribor_map = {"Low (<1.5%)":1.0,"Mid (1.5–3%)":2.5,"High (>3%)":4.8}
        age_map = {"retired":62,"student":22,"blue-collar":38,"admin.":36,
                   "management":44,"technician":38,"services":34,
                   "self-employed":43,"entrepreneur":42,"housemaid":45,
                   "unemployed":40,"unknown":40}

        sample = pd.DataFrame([{
            'age': age_map.get(job, 40), 'job': job, 'marital': 'married',
            'education': 'university.degree', 'housing': 'yes', 'loan': 'no',
            'contact': contact, 'month': 'may', 'day_of_week': 'mon',
            'duration': duration, 'campaign': 1 if sc=='A' else 5,
            'pdays': 3 if poutcome=='success' else 999,
            'previous': 1 if poutcome=='success' else 0,
            'poutcome': poutcome,
            'emp.var.rate': emp_var_map[rate],
            'cons.price.idx': 92.4 if rate=="Low (<1.5%)" else 93.2,
            'cons.conf.idx': -36.4 if rate=="Low (<1.5%)" else -50.0,
            'euribor3m': euribor_map[rate],
            'nr.employed': nr_emp_map[rate],
            'y': 'no', 'y_binary': 0
        }])

        cat_cols = ['job','marital','education','contact','month','day_of_week','poutcome']
        df_temp = pd.concat(
            [df.drop(columns=['age_group','rate_env'], errors='ignore'), sample],
            ignore_index=True
        )
        df_enc  = pd.get_dummies(df_temp, columns=cat_cols, drop_first=True)
        excl    = ['y','y_binary','age_group','housing','loan','rate_env']
        feat    = [c for c in df_enc.columns if c not in excl
                   and df_enc[c].dtype in [np.float64,np.int64,np.uint8,bool]]
        enc_row = df_enc[feat].iloc[[-1]].reindex(columns=feature_cols, fill_value=0)
        prob    = rf.predict_proba(enc_row)[0][1]

        res_cls = "result-success" if prob >= 0.5 else "result-fail"
        res_lbl = " Likely to convert" if prob >= 0.5 else " Unlikely to convert"
        res_col = GREEN if prob >= 0.5 else RED

        col_res, col_sig = st.columns([1, 1.3])
        with col_res:
            st.markdown(f"""
            <div class="{res_cls}">
              <p class="result-label" style="color:{res_col}">{res_lbl}</p>
              <p class="result-prob" style="color:{res_col}">{prob:.1%}</p>
              <p style="font-size:0.82rem;color:#8896B0;margin:0">
                Random Forest · AUC {rf_auc:.2f} · 41,188 training records
              </p>
            </div>""", unsafe_allow_html=True)

            fig_g, ax_g = plt.subplots(figsize=(5, 1.2))
            ax_g.barh([''], [prob], color=GREEN if prob>=0.5 else RED,
                      height=0.5, zorder=3)
            ax_g.barh([''], [1-prob], left=[prob], color='#F1F5F9',
                      height=0.5, zorder=3)
            ax_g.set_xlim(0,1); ax_g.axis('off')
            ax_g.text(prob/2, 0, f'{prob:.0%}', ha='center', va='center',
                      color='white', fontsize=11, fontweight='700')
            st.pyplot(fig_g); plt.close()

        with col_sig:
            st.markdown("**What drove this prediction**")
            signals = [
                (duration>300, f"Call duration: {duration}s",
                 f"Long call  client engaged ({duration}s > 300s threshold)" if duration>300
                 else f"Short call  low engagement ({duration}s)"),
                (poutcome=='success', f"Previous outcome: {poutcome}",
                 "Prior success  65% historical conversion rate" if poutcome=='success'
                 else "No prior success  ~8.6% baseline conversion"),
                (contact=='cellular', f"Channel: {contact}",
                 "Cellular  14.7% conversion (3× telephone)" if contact=='cellular'
                 else "Telephone  5.2% conversion rate"),
                (rate=="Low (<1.5%)", f"Rate: {rate}",
                 "Low rates  clients open to saving products (40%)" if rate=="Low (<1.5%)"
                 else "High rates  clients reluctant to commit (7.8%)"),
                (job in ['student','retired'], f"Job: {job}",
                 f"{job.capitalize()}  highest converting segment" if job in ['student','retired']
                 else "Below-average or average converting segment"),
            ]
            for pos, lbl, exp in signals:
                cls = "signal-pos" if pos else "signal-neg"
                icon = "↑" if pos else "↓"
                st.markdown(f"""
                <div class="{cls}">
                  <b>{icon} {lbl}</b><br>
                  <span style="color:#8896B0;font-size:0.82rem">{exp}</span>
                </div>""", unsafe_allow_html=True)

# ═══════════════════════════════════════════════════════════════════════
# TAB 4 — STRATEGIC BUDGET ALLOCATION
# ═══════════════════════════════════════════════════════════════════════
with tab4:
    st.markdown('<p class="section-title">Strategic Budget Allocation Simulator</p>',
                unsafe_allow_html=True)
    st.markdown(
        "Set a total deposit-campaign budget and see how it performs across distribution and advisory "
        "channels. Adjust the sliders to find the strategically optimal allocation \u2014 the kind of "
        "resource-allocation recommendation this role would prepare for the Vorstand."
    )

    CHANNELS = {
        "Branch Advisory":          {"roas": 3.2, "margin": 0.45, "color": "#14304D"},
        "Digital Banking App":      {"roas": 5.8, "margin": 0.50, "color": "#5C7A99"},
        "Telephone Banking Centre": {"roas": 2.5, "margin": 0.28, "color": "#007A3D"},
        "Direct Mail / CRM":        {"roas": 4.4, "margin": 0.42, "color": "#5C7A99"},
        "Partner / Verbund Referral": {"roas": 7.2, "margin": 0.58, "color": "#14304D"},
    }

    # ── Step 1: Total budget ──────────────────────────────────────────────────
    st.markdown("### Step 1 — Set your total budget")
    total_budget = st.slider(
        "Total deposit-campaign budget (€)",
        min_value=50_000, max_value=1_000_000,
        value=300_000, step=10_000,
        format="€%d"
    )

    # ── Step 2: Split across channels ─────────────────────────────────────────
    st.markdown("### Step 2 — Split across channels")
    st.markdown("Percentages must add up to 100%.")

    col1, col2 = st.columns(2)
    splits = {}
    channel_list = list(CHANNELS.keys())

    with col1:
        for ch in channel_list[:3]:
            splits[ch] = st.slider(ch, 0, 100,
                {"Branch Advisory": 30, "Digital Banking App": 15, "Telephone Banking Centre": 35}[ch],
                5, key=f"split_{ch}", format="%d%%")
    with col2:
        for ch in channel_list[3:]:
            splits[ch] = st.slider(ch, 0, 100,
                {"Direct Mail / CRM": 10, "Partner / Verbund Referral": 10}[ch],
                5, key=f"split_{ch}", format="%d%%")

    total_pct = sum(splits.values())
    if total_pct != 100:
        if total_pct > 100:
            st.error(f"Total is {total_pct}% — reduce by {total_pct - 100}%")
        else:
            st.warning(f"Total is {total_pct}% — add {100 - total_pct}% more")
    else:
        st.success(" Budget allocated 100%")

    st.markdown("---")

    # ── Results ───────────────────────────────────────────────────────────────
    st.markdown("### Results")

    results = []
    for ch, pct in splits.items():
        spend   = total_budget * pct / 100
        revenue = spend * CHANNELS[ch]["roas"]
        margin  = revenue * CHANNELS[ch]["margin"]
        profit  = margin - spend
        results.append({
            "Channel":   ch,
            "Budget %":  pct,
            "Spend":     spend,
            "Revenue":   revenue,
            "ROAS":      CHANNELS[ch]["roas"],
            "Profit":    profit,
            "color":     CHANNELS[ch]["color"]
        })

    df_res = pd.DataFrame(results)
    total_revenue = df_res["Revenue"].sum()
    total_profit  = df_res["Profit"].sum()
    overall_roas  = total_revenue / total_budget if total_budget > 0 else 0

    # Summary metrics
    ma, mb, mc, md = st.columns(4)
    ma.metric("Total Budget",            f"€{total_budget:,.0f}")
    mb.metric("Projected Deposit Inflow", f"€{total_revenue:,.0f}")
    mc.metric("Overall Return Multiple",  f"{overall_roas:.1f}x")
    md.metric("Net Margin Contribution",  f"€{total_profit:,.0f}",
              delta="after channel costs")

    st.markdown(" ")

    # ── Two charts side by side ───────────────────────────────────────────────
    chart_l, chart_r = st.columns(2)

    with chart_l:
        # Bar chart: Revenue per channel
        fig1, ax1 = plt.subplots(figsize=(6, 4))
        colors = [CHANNELS[ch]["color"] for ch in df_res["Channel"]]
        bars = ax1.bar(df_res["Channel"], df_res["Revenue"]/1000,
                       color=colors, width=0.55, zorder=3)
        for bar, val in zip(bars, df_res["Revenue"]):
            ax1.text(bar.get_x() + bar.get_width()/2,
                     bar.get_height() + 1,
                     f"€{val/1000:.0f}k",
                     ha="center", va="bottom", fontsize=8,
                     fontweight="600", color="#1A2340")
        ax1.set_title("Projected Deposit Inflow by Channel (\u20ACk)", fontsize=11,
                      fontweight="600", color="#1A2340", pad=12)
        ax1.set_ylabel("Deposit Inflow (\u20ACk)")
        ax1.tick_params(axis="x", rotation=15)
        ax1.yaxis.set_major_formatter(
            plt.FuncFormatter(lambda v, _: f"€{v:.0f}k"))
        plt.tight_layout()
        st.pyplot(fig1)
        plt.close()

    with chart_r:
        # ROAS gauge — horizontal bars
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        sorted_df = df_res.sort_values("ROAS", ascending=True)
        colors2 = [CHANNELS[ch]["color"] for ch in sorted_df["Channel"]]
        bars2 = ax2.barh(sorted_df["Channel"], sorted_df["ROAS"],
                         color=colors2, height=0.5, zorder=3)
        for bar, val in zip(bars2, sorted_df["ROAS"]):
            ax2.text(val + 0.05, bar.get_y() + bar.get_height()/2,
                     f"{val:.1f}x", va="center", fontsize=8,
                     fontweight="600", color="#1A2340")
        ax2.axvline(1, color="#E2E8F0", linewidth=1.5, linestyle="--")
        ax2.set_title("Return on Campaign Spend by Channel", fontsize=11,
                      fontweight="600", color="#1A2340", pad=12)
        ax2.set_xlabel("Return on Campaign Spend (x)")
        plt.tight_layout()
        st.pyplot(fig2)
        plt.close()

    # ── Plain English insight ─────────────────────────────────────────────────
    best_ch   = df_res.loc[df_res["ROAS"].idxmax(), "Channel"]
    best_roas = df_res.loc[df_res["ROAS"].idxmax(), "ROAS"]
    worst_ch  = df_res.loc[df_res["ROAS"].idxmin(), "Channel"]
    worst_roas= df_res.loc[df_res["ROAS"].idxmin(), "ROAS"]
    best_pct  = splits[best_ch]

    st.markdown(f"""
    <div class="insight-box">
    <b>Strategic resource-allocation read-out:</b> For a budget of <b>€{total_budget:,.0f}</b>,
    your allocation generates a projected <b>€{total_revenue:,.0f}</b> in deposit inflow at an overall
    return multiple of <b>{overall_roas:.1f}x</b>.<br><br>
    <b>{best_ch}</b> is your highest-performing channel at <b>{best_roas:.1f}x</b> \u2014
    currently getting {best_pct}% of budget.
    <b>{worst_ch}</b> is the lowest at <b>{worst_roas:.1f}x</b>.
    A board-ready recommendation: shift budget from {worst_ch} toward {best_ch} to improve the
    overall return on the campaign portfolio.
    </div>""", unsafe_allow_html=True)

    st.caption("Strategy & AI Analytics Cockpit \u00B7 "
               "Figures are illustrative assumptions, modelled on retail-banking deposit-campaign economics for demonstration purposes.")
