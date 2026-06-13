import streamlit as st
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.cluster import KMeans, DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score, davies_bouldin_score
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(
    page_title="Customer Segmentation",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    /* ── RICH INDIGO/VIOLET THEME matching the sidebar ── */
    html, body,
    [data-testid="stAppViewContainer"],
    [data-testid="stApp"],
    [data-testid="stMain"],
    .main, .block-container,
    [data-testid="stMain"] [data-testid="stVerticalBlock"] {
        background: linear-gradient(160deg, #A5B4FC 0%, #C4B5FD 50%, #D8B4FE 100%) !important;
    }
    /* Make sure nothing inside the sidebar ever gets the page gradient */
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"],
    section[data-testid="stSidebar"] [data-testid="stVerticalBlockBorderWrapper"] {
        background: transparent !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"],
    section[data-testid="stSidebar"] > div {
        background: linear-gradient(180deg, #4F46E5 0%, #6366F1 55%, #8B5CF6 100%) !important;
        border-right: none !important;
    }
    section[data-testid="stSidebar"] [data-testid="stVerticalBlock"] {
        gap: 0.4rem !important;
    }
    /* Default sidebar text = white */
    section[data-testid="stSidebar"] {
        color: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] p,
    section[data-testid="stSidebar"] span,
    section[data-testid="stSidebar"] label,
    section[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"],
    section[data-testid="stSidebar"] h1,
    section[data-testid="stSidebar"] h2,
    section[data-testid="stSidebar"] h3,
    section[data-testid="stSidebar"] svg {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
    }
    section[data-testid="stSidebar"] hr { border-color: rgba(255,255,255,0.18) !important; margin: 1rem 0 !important; }

    /* ── FILE UPLOADER: kill every white/dark box, blend into sidebar ── */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"],
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] > div > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section,
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] section > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"],
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > div,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] > button,
    section[data-testid="stSidebar"] div[data-testid="stFileUploaderDropzoneInput"],
    section[data-testid="stSidebar"] [class*="uploadedFile"],
    section[data-testid="stSidebar"] [class*="fileUploader"],
    section[data-testid="stSidebar"] [class*="stFileUploader"] {
        background: transparent !important;
        background-color: transparent !important;
        border-color: transparent !important;
        box-shadow: none !important;
    }
    /* Outer wrapper dashed border only */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] {
        border: 1.5px dashed rgba(255,255,255,0.5) !important;
        border-radius: 14px !important;
        padding: 0.5rem !important;
    }
    /* All text inside uploader = white */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] *,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] * {
        color: #FFFFFF !important;
        fill: #FFFFFF !important;
        background-color: transparent !important;
    }
    /* Browse/Upload button = frosted glass pill */
    section[data-testid="stSidebar"] [data-testid="stFileUploader"] button,
    section[data-testid="stSidebar"] [data-testid="stFileUploaderDropzone"] button {
        background: rgba(255,255,255,0.18) !important;
        border: 1.5px solid rgba(255,255,255,0.55) !important;
        border-radius: 10px !important;
        color: #FFFFFF !important;
        font-weight: 700 !important;
        box-shadow: none !important;
    }
    /* Uploaded file chip */
    section[data-testid="stSidebar"] [data-testid="stFileUploaderFile"],
    section[data-testid="stSidebar"] ul[data-testid],
    section[data-testid="stSidebar"] li {
        background: rgba(255,255,255,0.12) !important;
        border: 1px solid rgba(255,255,255,0.2) !important;
        border-radius: 10px !important;
    }

    /* ── Navigation: turn radio options into rounded nav buttons ── */
    section[data-testid="stSidebar"] [data-testid="stRadio"] > div {
        gap: 4px !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label {
        display: flex !important;
        align-items: center !important;
        width: 100% !important;
        padding: 10px 14px !important;
        border-radius: 12px !important;
        margin: 0 !important;
        cursor: pointer;
        transition: background 0.15s ease;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:hover {
        background: rgba(255,255,255,0.10) !important;
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label:has(input:checked) {
        background: rgba(255,255,255,0.22) !important;
        box-shadow: 0 2px 10px rgba(0,0,0,0.08);
    }
    section[data-testid="stSidebar"] [data-testid="stRadio"] label div p {
        font-size: 14px !important;
        font-weight: 800 !important;
    }
    /* Hide the default radio dot, the label icon/emoji is enough */
    section[data-testid="stSidebar"] [data-testid="stRadio"] label > div:first-child {
        display: none !important;
    }

    /* Typography */
    h1 { font-size: 26px !important; font-weight: 700 !important; color: #1E1B4B !important; }
    h2 { font-size: 18px !important; font-weight: 600 !important; color: #1E1B4B !important; }

    /* ── Colorful page header banners ── */
    .page-header {
        border-radius: 18px;
        padding: 1.8rem 2rem;
        margin-bottom: 1.4rem;
        box-shadow: 0 10px 30px rgba(99,102,241,0.25);
    }
    .page-header h1 {
        color: #FFFFFF !important;
        margin: 0 !important;
        font-size: 28px !important;
    }
    .page-header .sub {
        color: rgba(255,255,255,0.9) !important;
        font-size: 14px;
        margin-top: 6px;
    }
    .grad-indigo { background: linear-gradient(135deg, #4F46E5 0%, #818CF8 60%, #C084FC 100%); }
    .grad-cyan   { background: linear-gradient(135deg, #0EA5E9 0%, #22D3EE 50%, #34D399 100%); }
    .grad-purple { background: linear-gradient(135deg, #8B5CF6 0%, #C084FC 50%, #EC4899 100%); }
    .grad-orange { background: linear-gradient(135deg, #F59E0B 0%, #FB923C 50%, #EC4899 100%); }
    .grad-green  { background: linear-gradient(135deg, #10B981 0%, #34D399 50%, #6EE7B7 100%); }

    /* KPI cards */
    .kpi-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        border: none;
        border-top: 4px solid #6366F1;
        box-shadow: 0 4px 15px rgba(99,102,241,0.1);
    }
    .kpi-card.accent-indigo { border-top-color: #6366F1; }
    .kpi-card.accent-blue   { border-top-color: #2563EB; }
    .kpi-card.accent-green  { border-top-color: #16A34A; }
    .kpi-card.accent-orange { border-top-color: #F59E0B; }
    .kpi-card.accent-pink   { border-top-color: #EC4899; }
    .kpi-card.accent-cyan   { border-top-color: #06B6D4; }
    .kpi-card.accent-purple { border-top-color: #8B5CF6; }

    .kpi-label { font-size: 11px; font-weight: 700; color: #6366F1 !important; text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 6px; }
    .kpi-value { font-size: 30px; font-weight: 800; color: #1E1B4B !important; line-height: 1.1; }
    .kpi-sub   { font-size: 12px; color: #94A3B8 !important; margin-top: 4px; }

    /* Segment cards */
    .seg-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 1.3rem;
        border: none;
        box-shadow: 0 4px 15px rgba(99,102,241,0.1);
        height: 100%;
    }
    .seg-title  { font-size: 15px; font-weight: 700; color: #1E1B4B !important; margin-bottom: 2px; }
    .seg-count  { font-size: 30px; font-weight: 800; margin: 8px 0 2px; }
    .seg-detail { font-size: 12px; color: #64748B !important; margin: 3px 0; }

    /* Badges */
    .badge {
        display: inline-block; font-size: 11px; font-weight: 700;
        padding: 4px 14px; border-radius: 20px; margin-top: 10px;
    }
    .badge-blue   { background: #EFF6FF; color: #2563EB !important; }
    .badge-red    { background: #FEF2F2; color: #DC2626 !important; }
    .badge-green  { background: #F0FDF4; color: #16A34A !important; }
    .badge-amber  { background: #FFFBEB; color: #D97706 !important; }

    /* Section label */
    .sec-label {
        font-size: 11px; font-weight: 800; color: #6366F1 !important;
        text-transform: uppercase; letter-spacing: 0.1em;
        margin: 1.8rem 0 0.8rem;
    }

    /* Model cards */
    .model-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 1.3rem 1.5rem;
        border: none;
        box-shadow: 0 4px 15px rgba(99,102,241,0.1);
    }
    .model-best {
        background: linear-gradient(135deg, #4F46E5 0%, #8B5CF6 100%) !important;
        box-shadow: 0 8px 25px rgba(99,102,241,0.35) !important;
    }
    .model-best * { color: #FFFFFF !important; }
    .model-second {
        background: linear-gradient(135deg, #FFF7ED 0%, #FFEDD5 100%) !important;
        border: 1px solid #FED7AA !important;
    }

    /* Insight cards */
    .insight-card {
        background: #FFFFFF;
        border-radius: 16px;
        padding: 1.2rem 1.4rem;
        border: none;
        border-left: 4px solid #6366F1;
        box-shadow: 0 4px 15px rgba(99,102,241,0.1);
    }
    .insight-card.accent-cyan   { border-left-color: #06B6D4; }
    .insight-card.accent-pink   { border-left-color: #EC4899; }
    .insight-card.accent-green  { border-left-color: #16A34A; }
    .insight-card.accent-orange { border-left-color: #F59E0B; }
    .insight-title { font-size: 13px; font-weight: 700; color: #1E1B4B !important; margin-bottom: 4px; }
    .insight-text  { font-size: 12px; color: #64748B !important; line-height: 1.5; }

    /* Recommendation cards */
    .rec-card {
        border-radius: 14px; padding: 1rem 1.3rem;
        margin-bottom: 10px;
    }
    .rec-title { font-size: 14px; font-weight: 700; margin-bottom: 4px; }
    .rec-text  { font-size: 13px; }
    .rec-count { font-size: 12px; font-weight: 600; float: right; }

    /* Predict result */
    .pred-box {
        border-radius: 20px; padding: 2.5rem;
        text-align: center; margin-top: 1.2rem;
    }
    .pred-icon { font-size: 52px; margin-bottom: 10px; }
    .pred-name { font-size: 30px; font-weight: 800; margin-bottom: 10px; }
    .pred-text { font-size: 14px; line-height: 1.7; max-width: 500px; margin: 0 auto; }

    /* Divider */
    hr { border: none; border-top: 1px solid #E0E7FF !important; margin: 1.2rem 0; }

    /* Inputs */
    input, textarea {
        background-color: #FFFFFF !important;
        color: #1E1B4B !important;
        border: 1.5px solid #C7D2FE !important;
        border-radius: 10px !important;
    }
    input:focus { border-color: #6366F1 !important; box-shadow: 0 0 0 3px rgba(99,102,241,0.15) !important; }

    /* Button */
    .stButton > button {
        background: linear-gradient(135deg, #4F46E5, #8B5CF6) !important;
        color: white !important;
        border-radius: 12px !important;
        font-weight: 700 !important;
        border: none !important;
        padding: 0.65rem 1.5rem !important;
        box-shadow: 0 4px 15px rgba(99,102,241,0.35) !important;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #4338CA, #7C3AED) !important;
        box-shadow: 0 6px 20px rgba(99,102,241,0.45) !important;
    }

    /* File uploader */
    [data-testid="stFileUploader"] {
        background: #FFFFFF !important;
        border: 2px dashed #A5B4FC !important;
        border-radius: 12px !important;
    }

    /* Dataframe */
    [data-testid="stDataFrame"] thead tr th {
        background: #EEF2FF !important;
        color: #4F46E5 !important;
        font-weight: 700 !important;
    }

    /* ── Kill Streamlit's dark top toolbar so it matches the light theme ── */
    [data-testid="stHeader"],
    [data-testid="stToolbar"],
    [data-testid="stDecoration"] {
        background: #A5B4FC !important;
        background-image: none !important;
    }
    [data-testid="stHeader"] * ,
    [data-testid="stToolbar"] * {
        color: #4F46E5 !important;
    }

    /* ── Force every Plotly chart to render on a white card, never dark ── */
    [data-testid="stPlotlyChart"] {
        background: #FFFFFF !important;
        border-radius: 16px !important;
        padding: 0.8rem !important;
        box-shadow: 0 4px 15px rgba(99,102,241,0.1) !important;
    }

    /* Hide branding */
    #MainMenu { visibility: hidden; }
    footer     { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ── Helper: colorful page header ────────────────────────────────────────────────
def page_header(title, subtitle, gradient_class="grad-indigo"):
    st.markdown(f"""<div class='page-header {gradient_class}'>
        <h1>{title}</h1>
        <div class='sub'>{subtitle}</div>
    </div>""", unsafe_allow_html=True)


# ── Helper: render a Plotly chart using ITS OWN template, not Streamlit's dark theme ──
def chart(fig, **kwargs):
    fig.update_layout(
        paper_bgcolor="#FFFFFF",
        plot_bgcolor="#FFFFFF",
        font_color="#1E1B4B",
    )
    st.plotly_chart(fig, use_container_width=True, theme=None, **kwargs)


# ── Cache ──────────────────────────────────────────────────────────────────────
@st.cache_data
def load_and_process(file):
    df = pd.read_excel(file, engine='openpyxl')
    df = df.dropna(subset=['CustomerID'])
    df = df[~df['InvoiceNo'].astype(str).str.startswith('C')]
    df = df[df['Quantity'] > 0]
    df = df[df['UnitPrice'] > 0]
    df['TotalPrice'] = df['Quantity'] * df['UnitPrice']
    df['InvoiceDate'] = pd.to_datetime(df['InvoiceDate'])
    df['CustomerID'] = df['CustomerID'].astype(int)

    snapshot = df['InvoiceDate'].max() + pd.Timedelta(days=1)
    rfm = df.groupby('CustomerID').agg({
        'InvoiceDate': lambda x: (snapshot - x.max()).days,
        'InvoiceNo':   'nunique',
        'TotalPrice':  'sum'
    }).reset_index()
    rfm.columns = ['CustomerID', 'Recency', 'Frequency', 'Monetary']

    rfm_log = rfm[['Recency','Frequency','Monetary']].copy()
    for col in rfm_log.columns:
        rfm_log[col] = np.log1p(rfm_log[col])
    scaler = StandardScaler()
    rfm_scaled = scaler.fit_transform(rfm_log)

    km = KMeans(n_clusters=4, random_state=42, n_init=10)
    rfm['Cluster'] = km.fit_predict(rfm_scaled)

    db = DBSCAN(eps=0.3, min_samples=5)
    rfm['DBSCAN_Cluster'] = db.fit_predict(rfm_scaled)

    km_sil = silhouette_score(rfm_scaled, rfm['Cluster'])
    km_dbi = davies_bouldin_score(rfm_scaled, rfm['Cluster'])
    mask = rfm['DBSCAN_Cluster'] != -1
    db_sil = silhouette_score(rfm_scaled[mask], rfm['DBSCAN_Cluster'][mask])
    db_dbi = davies_bouldin_score(rfm_scaled[mask], rfm['DBSCAN_Cluster'][mask])

    pca = PCA(n_components=2, random_state=42)
    coords = pca.fit_transform(rfm_scaled)
    rfm['PCA1'] = coords[:,0]
    rfm['PCA2'] = coords[:,1]

    # Robust segment naming
    summary = rfm.groupby('Cluster')[['Recency','Frequency','Monetary']].mean()
    sorted_by_recency   = summary['Recency'].sort_values()
    sorted_by_frequency = summary['Frequency'].sort_values(ascending=False)
    sorted_by_monetary  = summary['Monetary'].sort_values(ascending=False)

    labels = {}
    labels[sorted_by_recency.index[0]]   = 'Champions'    # lowest recency = bought most recently
    labels[sorted_by_recency.index[-1]]  = 'Hibernating'  # highest recency = longest inactive
    labels[sorted_by_frequency.index[0]] = 'At-Risk'      # highest frequency = most orders
    # remaining cluster = Promising
    for c in summary.index:
        if c not in labels:
            labels[c] = 'Promising'

    rfm['Segment'] = rfm['Cluster'].map(labels)

    return df, rfm, rfm_scaled, scaler, km, (km_sil, km_dbi, db_sil, db_dbi)


# ── Sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style='padding:0.3rem 0 1rem;'>
        <div style='font-size:22px;font-weight:900;color:#FFFFFF;line-height:1.25;'>📊 Customer Segmentation</div>
        <div style='font-size:12px;font-weight:600;color:rgba(255,255,255,0.75);margin-top:4px;'>UCI Online Retail Dataset</div>
    </div>
    """, unsafe_allow_html=True)
    uploaded = st.file_uploader("Upload Online Retail.xlsx", type=['xlsx'])
    st.markdown("---")
    st.markdown("<div style='font-size:12px;font-weight:900;letter-spacing:0.12em;color:rgba(255,255,255,0.85);margin-bottom:8px;'>NAVIGATION</div>", unsafe_allow_html=True)
    page = st.radio("", [
        "🏠  Overview",
        "🔍  EDA",
        "📈  Clusters",
        "🎯  Segments",
        "⚡  Live Predictor"
    ], label_visibility="collapsed")
    st.markdown("---")
    st.markdown("<div style='font-size:13px;font-weight:700;color:rgba(255,255,255,0.9);line-height:2;'>SSUET · Artificial Intelligence Lab<br>Muhammad Yasir Mumtaz<br>Arham Fawad</div>", unsafe_allow_html=True)


# ── No file ────────────────────────────────────────────────────────────────────
if uploaded is None:
    page_header("Customer Segmentation", "Upload <b>Online Retail.xlsx</b> in the sidebar to begin.", "grad-indigo")

    accents = ["accent-indigo", "accent-blue", "accent-green", "accent-orange"]
    c1,c2,c3,c4 = st.columns(4)
    for (col, label, val, sub), accent in zip([
        (c1,"Dataset size","541,909","raw transactions"),
        (c2,"After cleaning","397,884","valid rows"),
        (c3,"Unique customers","4,338","for clustering"),
        (c4,"Segments","4","discovered by K-Means")
    ], accents):
        with col:
            st.markdown(f"""<div class='kpi-card {accent}'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{val}</div>
                <div class='kpi-sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    st.markdown("<div class='sec-label'>What this dashboard covers</div>", unsafe_allow_html=True)
    insight_accents = ["accent-indigo", "accent-cyan", "accent-purple", "accent-orange", "accent-green"]
    c1,c2,c3,c4,c5 = st.columns(5)
    for (col, icon, title, desc), accent in zip([
        (c1,"🏠","Overview","KPIs, segment cards, model comparison"),
        (c2,"🔍","EDA","Revenue trends, distributions, country analysis"),
        (c3,"📈","Clusters","Elbow, silhouette, PCA 2D & 3D views"),
        (c4,"🎯","Segments","Radar chart, pie chart, business actions"),
        (c5,"⚡","Predictor","Enter RFM values → instant segment prediction"),
    ], insight_accents):
        with col:
            st.markdown(f"""<div class='insight-card {accent}'>
                <div style='font-size:22px;margin-bottom:6px;'>{icon}</div>
                <div class='insight-title'>{title}</div>
                <div class='insight-text'>{desc}</div>
            </div>""", unsafe_allow_html=True)
    st.stop()


# ── Load ───────────────────────────────────────────────────────────────────────
with st.spinner("Processing 541,909 rows — takes about 2 minutes..."):
    df, rfm, rfm_scaled, scaler, km_model, scores = load_and_process(uploaded)

km_sil, km_dbi, db_sil, db_dbi = scores
SEG_COLORS = {
    'Champions':   '#2563EB',
    'At-Risk':     '#DC2626',
    'Promising':   '#16A34A',
    'Hibernating': '#8B5CF6'
}
CHART_TEMPLATE = "plotly_white"


# ══════════════════════════════════════════════════════════════════════════════
# OVERVIEW
# ══════════════════════════════════════════════════════════════════════════════
if page == "🏠  Overview":
    page_header(
        "Customer Segmentation Dashboard",
        "End-to-end clustering · UCI Online Retail · 4,338 customers",
        "grad-indigo"
    )

    # KPI row
    c1,c2,c3,c4,c5 = st.columns(5)
    total_rev = df['TotalPrice'].sum()
    avg_order = df.groupby('InvoiceNo')['TotalPrice'].sum().mean()
    kpi_accents = ["accent-indigo", "accent-blue", "accent-green", "accent-orange", "accent-pink"]
    for (col, label, val, sub), accent in zip([
        (c1,"Total rows",f"{df.shape[0]:,}","raw transactions"),
        (c2,"Unique customers",f"{rfm.shape[0]:,}","after cleaning"),
        (c3,"Total revenue",f"£{total_rev/1e6:.2f}M","all transactions"),
        (c4,"Avg order value",f"£{avg_order:.0f}","per invoice"),
        (c5,"K-Means silhouette",f"{km_sil:.3f}","higher = better"),
    ], kpi_accents):
        with col:
            st.markdown(f"""<div class='kpi-card {accent}'>
                <div class='kpi-label'>{label}</div>
                <div class='kpi-value'>{val}</div>
                <div class='kpi-sub'>{sub}</div>
            </div>""", unsafe_allow_html=True)

    # Segment cards
    st.markdown("<div class='sec-label'>Customer segments</div>", unsafe_allow_html=True)
    segs = rfm.groupby('Segment').agg(
        Count=('CustomerID','count'),
        Recency=('Recency','mean'),
        Frequency=('Frequency','mean'),
        Monetary=('Monetary','mean')
    ).reset_index()

    cfg = {
        'Champions':   ('#2563EB','🏆','badge-blue',  'Reward with perks'),
        'At-Risk':     ('#DC2626','⚠️','badge-red',   'Win-back campaign'),
        'Promising':   ('#16A34A','🌱','badge-green', 'Onboarding offers'),
        'Hibernating': ('#8B5CF6','😴','badge-amber', 'Re-engage or remove'),
    }
    cols = st.columns(4)
    for i, seg in enumerate(['Champions','At-Risk','Promising','Hibernating']):
        row = segs[segs['Segment']==seg]
        if row.empty:
            continue
        row = row.iloc[0]
        color, icon, badge, action = cfg[seg]
        with cols[i]:
            st.markdown(f"""<div class='seg-card' style='border-top:4px solid {color};'>
                <div class='seg-title'>{icon} {seg}</div>
                <div class='seg-count' style='color:{color};'>{int(row['Count']):,}</div>
                <div class='seg-detail'>customers</div>
                <hr/>
                <div class='seg-detail'>📅 Recency: {row['Recency']:.0f} days</div>
                <div class='seg-detail'>🔁 Frequency: {row['Frequency']:.1f} orders</div>
                <div class='seg-detail'>💷 Monetary: £{row['Monetary']:,.0f}</div>
                <div><span class='badge {badge}'>{action}</span></div>
            </div>""", unsafe_allow_html=True)

    # Quick insights
    st.markdown("<div class='sec-label'>Quick insights</div>", unsafe_allow_html=True)
    top_seg = segs.loc[segs['Count'].idxmax(),'Segment']
    top_rev_seg = segs.loc[segs['Monetary'].idxmax(),'Segment']
    best_freq = segs.loc[segs['Frequency'].idxmax(),'Segment']
    c1,c2,c3,c4 = st.columns(4)
    insight_accents = ["accent-indigo", "accent-green", "accent-pink", "accent-orange"]
    for (col, icon, title, text), accent in zip([
        (c1,"👥","Largest segment",f"{top_seg} has the most customers at {int(segs.loc[segs['Segment']==top_seg,'Count'].values[0]):,}"),
        (c2,"💰","Highest spenders",f"{top_rev_seg} customers spend the most on average"),
        (c3,"🔁","Most frequent buyers",f"{best_freq} customers order most frequently"),
        (c4,"📊","Best model","K-Means outperformed DBSCAN with silhouette 0.337 vs 0.05"),
    ], insight_accents):
        with col:
            st.markdown(f"""<div class='insight-card {accent}'>
                <div style='font-size:20px;margin-bottom:6px;'>{icon}</div>
                <div class='insight-title'>{title}</div>
                <div class='insight-text'>{text}</div>
            </div>""", unsafe_allow_html=True)

    # Model comparison
    st.markdown("<div class='sec-label'>Model comparison</div>", unsafe_allow_html=True)
    c1,c2 = st.columns(2)
    with c1:
        st.markdown(f"""<div class='model-card model-best'>
            <div style='display:flex;justify-content:space-between;align-items:center;margin-bottom:12px;'>
                <span style='font-size:16px;font-weight:700;color:#FFFFFF;'>K-Means</span>
                <span style='background:rgba(255,255,255,0.2);color:#FFFFFF;font-size:11px;font-weight:700;padding:4px 12px;border-radius:20px;'>✓ Best model</span>
            </div>
            <div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;'>
                <div><div style='font-size:11px;font-weight:700;color:rgba(255,255,255,0.7);text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;'>Silhouette score</div><div style='font-size:26px;font-weight:800;color:#FFFFFF;'>{km_sil:.3f}</div></div>
                <div><div style='font-size:11px;font-weight:700;color:rgba(255,255,255,0.7);text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;'>Davies-Bouldin</div><div style='font-size:26px;font-weight:800;color:#FFFFFF;'>{km_dbi:.3f}</div></div>
            </div>
            <div style='font-size:12px;color:rgba(255,255,255,0.6);margin-top:10px;'>Higher silhouette = better · Lower Davies-Bouldin = better</div>
        </div>""", unsafe_allow_html=True)
    with c2:
        st.markdown(f"""<div class='model-card model-second'>
            <div style='margin-bottom:12px;'>
                <span style='font-size:16px;font-weight:700;color:#9A3412;'>DBSCAN</span>
            </div>
            <div style='display:grid;grid-template-columns:1fr 1fr;gap:12px;'>
                <div><div style='font-size:11px;font-weight:700;color:#C2410C;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;'>Silhouette score</div><div style='font-size:26px;font-weight:800;color:#C2410C;'>{db_sil:.3f}</div></div>
                <div><div style='font-size:11px;font-weight:700;color:#C2410C;text-transform:uppercase;letter-spacing:0.08em;margin-bottom:4px;'>Davies-Bouldin</div><div style='font-size:26px;font-weight:800;color:#C2410C;'>{db_dbi:.3f}</div></div>
            </div>
            <div style='font-size:12px;color:#C2410C;margin-top:10px;'>Found noise points (label -1) · Less suitable for this dataset</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# EDA
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🔍  EDA":
    page_header(
        "Exploratory Data Analysis",
        "Revenue trends, distributions & country analysis",
        "grad-cyan"
    )

    country_rev = df.groupby('Country')['TotalPrice'].sum().sort_values(ascending=False).head(10).reset_index()
    fig1 = px.bar(country_rev, x='TotalPrice', y='Country', orientation='h',
                  title='Top 10 countries by revenue',
                  labels={'TotalPrice':'Revenue (£)','Country':''},
                  color='TotalPrice',
                  color_continuous_scale=['#A5F3FC','#06B6D4','#0E7490'],
                  template=CHART_TEMPLATE)
    fig1.update_layout(yaxis={'categoryorder':'total ascending'}, height=360, coloraxis_showscale=False)
    chart(fig1)

    c1,c2 = st.columns(2)
    df['Month'] = df['InvoiceDate'].dt.to_period('M').astype(str)
    monthly = df.groupby('Month')['TotalPrice'].sum().reset_index()
    fig2 = px.line(monthly, x='Month', y='TotalPrice',
                   title='Monthly revenue trend',
                   labels={'TotalPrice':'Revenue (£)','Month':''},
                   markers=True, color_discrete_sequence=['#16A34A'],
                   template=CHART_TEMPLATE)
    fig2.update_traces(fill='tozeroy', fillcolor='rgba(22,163,74,0.1)')
    fig2.update_layout(height=320)
    with c1:
        chart(fig2)

    spend = df.groupby('CustomerID')['TotalPrice'].sum().reset_index()
    spend = spend[spend['TotalPrice'] < 20000]
    fig3 = px.histogram(spend, x='TotalPrice', nbins=50,
                        title='Customer spend distribution (under £20k)',
                        labels={'TotalPrice':'Total spend (£)'},
                        color_discrete_sequence=['#EC4899'],
                        template=CHART_TEMPLATE)
    fig3.update_layout(height=320)
    with c2:
        chart(fig3)

    st.markdown("<div class='sec-label'>RFM distributions</div>", unsafe_allow_html=True)
    c1,c2,c3 = st.columns(3)
    for container, col, title, color in [
        (c1,'Recency',  'Recency distribution',   '#2563EB'),
        (c2,'Frequency','Frequency distribution', '#16A34A'),
        (c3,'Monetary', 'Monetary distribution',  '#F59E0B')
    ]:
        fig = px.histogram(rfm, x=col, nbins=40, title=title,
                           color_discrete_sequence=[color], template=CHART_TEMPLATE)
        fig.update_layout(height=280)
        with container:
            chart(fig)

    # Stats table
    st.markdown("<div class='sec-label'>RFM summary statistics</div>", unsafe_allow_html=True)
    st.dataframe(rfm[['Recency','Frequency','Monetary']].describe().round(2), use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
# CLUSTERS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "📈  Clusters":
    page_header(
        "Cluster Analysis",
        "Elbow method, silhouette scores & PCA visualization",
        "grad-purple"
    )

    st.markdown("<div class='sec-label'>Finding optimal K</div>", unsafe_allow_html=True)
    inertia, sil = [], []
    for k in range(2,11):
        km = KMeans(n_clusters=k, random_state=42, n_init=10)
        km.fit(rfm_scaled)
        inertia.append(km.inertia_)
        sil.append(silhouette_score(rfm_scaled, km.labels_))

    c1,c2 = st.columns(2)
    fig_e = px.line(x=list(range(2,11)), y=inertia, markers=True,
                    title='Elbow method — inertia vs K',
                    labels={'x':'Number of clusters K','y':'Inertia'},
                    color_discrete_sequence=['#8B5CF6'], template=CHART_TEMPLATE)
    fig_e.update_traces(fill='tozeroy', fillcolor='rgba(139,92,246,0.1)')
    fig_e.update_layout(height=320)
    with c1:
        chart(fig_e)

    fig_s = px.line(x=list(range(2,11)), y=sil, markers=True,
                    title='Silhouette score per K',
                    labels={'x':'Number of clusters K','y':'Silhouette score'},
                    color_discrete_sequence=['#EC4899'], template=CHART_TEMPLATE)
    fig_s.update_traces(fill='tozeroy', fillcolor='rgba(236,72,153,0.1)')
    fig_s.update_layout(height=320)
    with c2:
        chart(fig_s)

    st.markdown("<div class='sec-label'>PCA cluster visualization</div>", unsafe_allow_html=True)
    fig_pca = px.scatter(rfm, x='PCA1', y='PCA2',
                         color='Segment', color_discrete_map=SEG_COLORS,
                         hover_data=['Recency','Frequency','Monetary'],
                         title='Customer segments — PCA 2D view',
                         opacity=0.7, template=CHART_TEMPLATE)
    fig_pca.update_layout(height=500)
    chart(fig_pca)

    st.markdown("<div class='sec-label'>3D RFM space</div>", unsafe_allow_html=True)
    fig_3d = px.scatter_3d(rfm, x='Recency', y='Frequency', z='Monetary',
                           color='Segment', color_discrete_map=SEG_COLORS,
                           title='Customers in RFM space', opacity=0.6)
    fig_3d.update_layout(height=550)
    chart(fig_3d)


# ══════════════════════════════════════════════════════════════════════════════
# SEGMENTS
# ══════════════════════════════════════════════════════════════════════════════
elif page == "🎯  Segments":
    page_header(
        "Segment Profiles",
        "RFM radar charts, distribution & business recommendations",
        "grad-orange"
    )

    summary = rfm.groupby('Segment').agg(
        Customers=('CustomerID','count'),
        Avg_Recency=('Recency','mean'),
        Avg_Frequency=('Frequency','mean'),
        Avg_Monetary=('Monetary','mean')
    ).round(1).reset_index()
    summary.columns = ['Segment','Customers','Avg Recency (days)','Avg Frequency','Avg Monetary (£)']
    st.dataframe(summary, use_container_width=True, hide_index=True)

    c1,c2 = st.columns(2)

    # Radar
    radar = rfm.groupby('Segment')[['Recency','Frequency','Monetary']].mean()
    mm = MinMaxScaler()
    radar_norm = pd.DataFrame(mm.fit_transform(radar), columns=radar.columns, index=radar.index)
    categories = ['Recency','Frequency','Monetary']
    fig_r = go.Figure()
    for seg in radar_norm.index:
        vals = radar_norm.loc[seg].tolist() + [radar_norm.loc[seg].tolist()[0]]
        fig_r.add_trace(go.Scatterpolar(
            r=vals, theta=categories+[categories[0]],
            fill='toself', name=seg,
            line_color=SEG_COLORS.get(seg,'#333')
        ))
    fig_r.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0,1])),
        title='RFM radar chart — normalized', height=420,
        template=CHART_TEMPLATE
    )
    with c1:
        chart(fig_r)

    # Pie
    seg_counts = rfm['Segment'].value_counts().reset_index()
    seg_counts.columns = ['Segment','Count']
    fig_pie = px.pie(seg_counts, names='Segment', values='Count',
                     color='Segment', color_discrete_map=SEG_COLORS,
                     title='Customer distribution', template=CHART_TEMPLATE, hole=0.45)
    fig_pie.update_layout(height=420)
    with c2:
        chart(fig_pie)

    # Recommendations
    st.markdown("<div class='sec-label'>Business recommendations</div>", unsafe_allow_html=True)
    recs = {
        'Champions':   ('#EFF6FF','#1D4ED8','🏆','Reward with loyalty perks, request reviews, offer early access to new products.'),
        'At-Risk':     ('#FEF2F2','#DC2626','⚠️','VIP treatment, exclusive discounts, personal outreach to re-engage high spenders.'),
        'Promising':   ('#F0FDF4','#16A34A','🌱','Onboarding campaigns, first purchase incentives, product recommendations.'),
        'Hibernating': ('#F5F3FF','#7C3AED','😴','Aggressive re-engagement emails with big discounts or remove from active list.'),
    }
    for seg, (bg, color, icon, action) in recs.items():
        count = len(rfm[rfm['Segment']==seg])
        st.markdown(f"""<div class='rec-card' style='background:{bg};border-color:{bg};'>
            <div class='rec-title' style='color:{color};'>{icon} {seg} <span class='rec-count' style='color:{color};'>{count:,} customers</span></div>
            <div class='rec-text' style='color:{color};opacity:0.85;'>{action}</div>
        </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
# LIVE PREDICTOR
# ══════════════════════════════════════════════════════════════════════════════
elif page == "⚡  Live Predictor":
    page_header(
        "Live Customer Predictor",
        "Enter a customer's RFM values — the trained model predicts their segment instantly.",
        "grad-green"
    )

    c1,c2,c3 = st.columns(3)
    with c1:
        recency   = st.number_input("📅 Recency (days since last purchase)", min_value=1, max_value=400, value=30)
    with c2:
        frequency = st.number_input("🔁 Frequency (number of orders)", min_value=1, max_value=300, value=5)
    with c3:
        monetary  = st.number_input("💷 Monetary (total spend in £)", min_value=1, max_value=300000, value=1200)

    st.markdown("")
    if st.button("⚡  Predict Segment", use_container_width=True):
        inp = np.array([[np.log1p(recency), np.log1p(frequency), np.log1p(monetary)]])
        inp_scaled = scaler.transform(inp)
        cluster = km_model.predict(inp_scaled)[0]

        summary = rfm.groupby('Cluster')[['Recency','Frequency','Monetary']].mean()
        sorted_r = summary['Recency'].sort_values()
        sorted_f = summary['Frequency'].sort_values(ascending=False)
        label_map = {}
        label_map[sorted_r.index[0]]  = 'Champions'
        label_map[sorted_r.index[-1]] = 'Hibernating'
        label_map[sorted_f.index[0]]  = 'At-Risk'
        for c in summary.index:
            if c not in label_map:
                label_map[c] = 'Promising'
        seg = label_map[cluster]

        actions = {
            'Champions':   ('#EFF6FF','#1D4ED8','🏆','High-value active customer. Reward them with loyalty perks and exclusive early access. Prioritize keeping them engaged.'),
            'At-Risk':     ('#FEF2F2','#DC2626','⚠️','Very high-value customer showing risk signals. Send a personalized win-back offer immediately with a premium discount.'),
            'Promising':   ('#F0FDF4','#16A34A','🌱','Customer showing growth potential. Send onboarding offers and product recommendations to push toward higher engagement.'),
            'Hibernating': ('#F5F3FF','#7C3AED','😴','Customer has gone quiet for a long time. Send aggressive re-engagement campaign with a big discount or remove from active list.'),
        }
        bg, color, icon, advice = actions[seg]

        st.markdown(f"""<div class='pred-box' style='background:{bg};border-color:{bg};'>
            <div class='pred-icon'>{icon}</div>
            <div class='pred-name' style='color:{color};'>{seg}</div>
            <div class='pred-text' style='color:{color};opacity:0.85;'>{advice}</div>
        </div>""", unsafe_allow_html=True)

        st.markdown("<div class='sec-label'>Input summary</div>", unsafe_allow_html=True)
        ci1,ci2,ci3 = st.columns(3)
        input_accents = ["accent-cyan", "accent-green", "accent-orange"]
        for (container, label, val, unit), accent in zip([
            (ci1,'Recency',recency,'days'),
            (ci2,'Frequency',frequency,'orders'),
            (ci3,'Monetary',monetary,'£')
        ], input_accents):
            with container:
                st.markdown(f"""<div class='kpi-card {accent}'>
                    <div class='kpi-label'>{label}</div>
                    <div class='kpi-value'>{val:,} <span style='font-size:14px;color:#9CA3AF;'>{unit}</span></div>
                </div>""", unsafe_allow_html=True)

    # Reference table
    st.markdown("<div class='sec-label'>Segment reference guide</div>", unsafe_allow_html=True)
    ref = pd.DataFrame({
        'Segment':   ['Champions','At-Risk','Promising','Hibernating'],
        'Recency':   ['Very low (recent)','Low (recent)','Medium','Very high (inactive)'],
        'Frequency': ['Medium','Very high','Medium','Very low'],
        'Monetary':  ['Medium','Very high','Medium','Low'],
        'Action':    ['Reward & retain','VIP win-back','Nurture & grow','Re-engage or remove']
    })
    st.dataframe(ref, use_container_width=True, hide_index=True)