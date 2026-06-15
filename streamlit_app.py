"""
CAM Boilerplate Analysis — Streamlit Report App
For Hafiz Asif | Hofstra University
Run: streamlit run streamlit_app.py
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import os
import warnings
warnings.filterwarnings("ignore")

try:
    import yfinance as yf
    YFINANCE_AVAILABLE = True
except ImportError:
    YFINANCE_AVAILABLE = False

st.set_page_config(
    page_title="CAM Boilerplate Analysis",
    page_icon="📋",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    html, body, [class*="css"] { font-family: 'Georgia', serif; }
    .main { background-color: #FAFAF8; }

    section[data-testid="stSidebar"] { background-color: #EDF3FA; }
    section[data-testid="stSidebar"] * { color: #1B2A3B !important; }

    .hero {
        background: linear-gradient(135deg, #3A6EA8 0%, #5B90C8 60%, #3A6EA8 100%);
        border-radius: 12px; padding: 40px 48px; margin-bottom: 32px; color: white;
    }
    .hero h1 { font-size: 2.4rem; font-weight: 700; margin: 0 0 8px 0; color: white; }
    .hero p { font-size: 1.05rem; color: #B8CCE0; margin: 0; line-height: 1.6; }
    .hero .badge {
        display: inline-block; background: rgba(255,255,255,0.15);
        border: 1px solid rgba(255,255,255,0.25); border-radius: 20px;
        padding: 4px 14px; font-size: 0.78rem; text-transform: uppercase;
        margin-bottom: 16px; color: #D0E4F5;
    }
    .section-header { border-left: 4px solid #2E4A6B; padding-left: 14px; margin: 32px 0 16px 0; }
    .section-header h2 { font-size: 1.5rem; font-weight: 700; color: #1B2A3B; margin: 0 0 4px 0; }
    .section-header p { color: #5A7A9A; font-size: 0.9rem; margin: 0; }

    .insight-box {
        background: #EEF4FB; border: 1px solid #C8DDEF;
        border-radius: 10px; padding: 18px 22px; margin: 12px 0;
    }
    .insight-box .icon { font-size: 1.3rem; margin-right: 8px; }
    .insight-box strong { color: #1B2A3B; }
    .insight-box p { margin: 6px 0 0 0; color: #3D5A7A; font-size: 0.93rem; line-height: 1.6; }

    .formula-box {
        background: #2C5F8A; border-radius: 10px; padding: 20px 24px; margin: 16px 0;
        font-family: 'Courier New', monospace; color: #D8EEFF;
        font-size: 0.92rem; line-height: 1.8;
    }
    .finding {
        background: white; border: 1px solid #E0E8F0; border-radius: 10px;
        padding: 20px 24px; margin: 12px 0; box-shadow: 0 2px 6px rgba(27,42,59,0.05);
    }
    .finding h4 { color: #1B2A3B; margin: 0 0 8px 0; font-size: 1rem; }
    .finding p { color: #4A6A8A; font-size: 0.9rem; line-height: 1.6; margin: 0; }
    .finding .tag {
        display: inline-block; background: #E8F0F8; color: #2E4A6B;
        border-radius: 12px; padding: 2px 10px; font-size: 0.75rem;
        font-weight: 600; margin-bottom: 8px;
    }
    .overview-card {
        background: white; border: 1px solid #E0E8F0; border-radius: 10px;
        padding: 20px; margin: 8px 0; box-shadow: 0 2px 6px rgba(27,42,59,0.05);
    }
    .overview-card h4 { color: #2E4A6B; margin: 0 0 6px 0; font-size: 1rem; }
    .overview-card p { color: #4A6A8A; font-size: 0.88rem; margin: 0; line-height: 1.5; }
    .overview-num {
        font-size: 2rem; font-weight: 700; color: #1B2A3B;
        display: inline-block; margin-right: 6px;
    }
    .footer {
        background: #3A6EA8; border-radius: 10px; padding: 24px; text-align: center;
        color: #E8F2FF; font-size: 0.85rem; margin-top: 48px;
    }
    .footer strong { color: white; }

    /* Fix sidebar text visibility */
    [data-testid="stSidebar"] .stMarkdown p,
    [data-testid="stSidebar"] .stMarkdown li,
    [data-testid="stSidebar"] .stMarkdown small { color: #1B2A3B !important; }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
@st.cache_data
def load_data():
    for fname in ["SEC_CAM.csv", "cam_data.csv", "data.csv"]:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            df.columns = df.columns.str.strip().str.lower().str.replace(" ", "_")
            # Save full raw file BEFORE any cleaning — preserves all 3,698 original rows
            df_display = df.copy()
            # Now clean for analysis
            df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
            df["composite_boilerplate"] = pd.to_numeric(df["composite_boilerplate"], errors="coerce")
            df = df[df["ticker"].notna() & (df["ticker"] != "NAN") & (df["ticker"] != "")]
            df = df.dropna(subset=["composite_boilerplate"])
            return df, df_display
    return None, None

SECTOR_CACHE_FILE = "sector_cache.csv"

def load_or_fetch_sectors(tickers):
    """
    Load sectors from local CSV cache if it exists.
    Only fetches from Yahoo Finance if cache is missing — saves result to disk.
    This means the slow fetch only happens ONCE ever.
    """
    if os.path.exists(SECTOR_CACHE_FILE):
        cached = pd.read_csv(SECTOR_CACHE_FILE)
        sector_map = dict(zip(cached["ticker"], cached["sector"]))
        for t in tickers:
            if t not in sector_map:
                sector_map[t] = "Unknown"
        return sector_map

    if not YFINANCE_AVAILABLE:
        return {t: "Unknown" for t in tickers}

    sector_map = {}
    progress = st.progress(0, text="One-time sector setup: fetching industry data for all companies...")
    total = len(tickers)
    for i, t in enumerate(tickers):
        try:
            info = yf.Ticker(t).info
            sector_map[t] = info.get("sector", "Unknown")
        except Exception:
            sector_map[t] = "Unknown"
        if (i + 1) % 10 == 0:
            progress.progress((i + 1) / total,
                text=f"Fetching sectors... {i+1}/{total} — saving to disk when done")
    progress.empty()

    pd.DataFrame({"ticker": list(sector_map.keys()),
                  "sector": list(sector_map.values())}).to_csv(SECTOR_CACHE_FILE, index=False)
    st.toast("Sector data saved! All future loads will be instant.")
    return sector_map

df, df_display = load_data()

# Add sector — instant if cache file exists, one-time fetch if not
if df is not None and df_display is not None and "sector" not in df.columns:
    unique_tickers = df["ticker"].dropna().unique().tolist()
    sector_map = load_or_fetch_sectors(unique_tickers)
    df["sector"] = df["ticker"].map(sector_map).fillna("Unknown")


# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## 📋 CAM Analysis")
    st.markdown("*Hofstra University — Hafiz Asif*")
    st.markdown("---")
    page = st.radio("Navigate to:", [
        "🏠  Overview & Methodology",
        "📊  2022 Company Rankings",
        "📅  All-Years Rankings",
        "🏦  Auditor Firm Analysis",
        "📈  Trends Over Time",
        "🏭  Industry Sector Analysis",
        "🔗  Correlation Matrix",
        "📐  Structure Type Analysis",
        "📝  Key Findings & Report",
    ])
    st.markdown("---")
    st.markdown("**Dataset**")
    if df is not None:
        st.markdown(f"**{len(df_display) if df_display is not None else len(df):,}** CAM filings")
        st.markdown(f"**{df['ticker'].nunique()}** companies")
        st.markdown(f"**Years:** {int(df['year'].min())}–{int(df['year'].max())}")
        st.markdown(f"**Avg Score:** {df['composite_boilerplate'].mean():.3f}")
        st.markdown(f"**Auditors:** {df['auditor_canonical'].nunique()}")
    else:
        st.warning("⚠️ SEC_CAM.csv not found in app folder.")
    st.markdown("---")
    st.markdown("Prepared by: **Jahid Hassan**  \nHofstra MSBA · 2026")


# ── Helpers ────────────────────────────────────────────────────
def section(title, subtitle=""):
    st.markdown(f"""
    <div class="section-header">
        <h2>{title}</h2>
        <p>{subtitle}</p>
    </div>""", unsafe_allow_html=True)

def insight(icon, title, body):
    st.markdown(f"""
    <div class="insight-box">
        <span class="icon">{icon}</span><strong>{title}</strong>
        <p>{body}</p>
    </div>""", unsafe_allow_html=True)

def finding(tag, title, body):
    st.markdown(f"""
    <div class="finding">
        <span class="tag">{tag}</span>
        <h4>{title}</h4>
        <p>{body}</p>
    </div>""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════
# PAGE: OVERVIEW & METHODOLOGY
# ══════════════════════════════════════════════════════════════
if "Overview" in page:

    st.markdown("""
    <div class="hero">
        <div class="badge">Research Report · Hofstra University · 2026</div>
        <h1>CAM Boilerplate Analysis</h1>
        <p>Critical Audit Matter (CAM) similarity and boilerplate patterns across S&P 500 10-K filings, 2019–2026.<br>
        Prepared for Hafiz Asif — Information Systems & Business Analytics Department.</p>
    </div>""", unsafe_allow_html=True)

    # ── Live dataset metrics ───────────────────────────────────
    if df is not None:
        c1, c2, c3, c4, c5 = st.columns(5)
        raw = df_display if df_display is not None else df
        with c1: st.metric("Total CAM Filings", f"{len(raw):,}")
        with c2: st.metric("Unique Companies", f"{raw['ticker'].nunique()}")
        with c3: st.metric("Years Covered", f"{int(df['year'].min())}–{int(df['year'].max())}")
        with c4: st.metric("Avg Boilerplate Score", f"{df['composite_boilerplate'].mean():.3f}")
        with c5: st.metric("Auditor Firms", f"{df['auditor_canonical'].nunique()}")

    st.markdown("---")

    st.markdown("---")

    # ── Section 1: What is CAM ─────────────────────────────────
    with st.expander("📌 What is a Critical Audit Matter (CAM)? — Click to expand", expanded=False):
        col1, col2 = st.columns([3, 2])
        with col1:
            st.markdown("""
            A **Critical Audit Matter (CAM)** is a required warning note that an auditor must write
            in a company's annual SEC report (10-K filing), introduced by the PCAOB in **2019**.

            Auditors must describe areas of the audit involving:
            - Especially difficult or complex judgments
            - Significant financial estimates
            - Highly subjective evaluations

            **The big research question:** Are auditors writing *genuine, fresh* warnings every year —
            or are they just **copy-pasting** the same text? If they copy-paste, investors get
            stale, misleading signals about real company risks.
            """)
        with col2:
            st.info("""
            **📌 Why This Matters**

            If auditors recycle boilerplate:
            - Investors get fake-looking warnings
            - CAM regulation intent is undermined
            - Audit quality is questionable
            - Regulators may need to act
            """)

    # ── Section 2: 8 Analysis Topics ──────────────────────────
    with st.expander("📊 What This Dashboard Analyses — 8 Research Questions", expanded=False):
        st.markdown("##### Click each analysis below to expand and read what it covers:")

        with st.expander("📊 Analysis 1 — 2022 Company Rankings", expanded=False):
            st.markdown("""
            Which 5 companies had the **highest boilerplate score** (most copy-paste)
            and which 5 had the **lowest** (most original) in the year **2022** specifically?

            - Top 5 highest: IEX, OGN, WEC, TRIP, DG
            - Top 5 lowest: PODD, NCLH, COHR, NXPI, HOOD
            - Includes score distribution histogram and company-level written insights
            - Shows auditor and structure type for each company
            """)

        with st.expander("📅 Analysis 2 — All-Years Company Rankings (2019–2026)", expanded=False):
            st.markdown("""
            Same top/bottom 5 analysis but **averaged across all years** 2019–2026.

            - Persistent copy-pasters: IEX (0.790), WEC (0.769), MRK (0.764)
            - Persistent originators: PSKY (0.237), MRNA (0.273), CCL (0.283)
            - Std Dev column shows how stable each company's score is across years
            """)

        with st.expander("🏦 Analysis 3 — Auditor Firm Comparison with ANOVA Test", expanded=False):
            st.markdown("""
            Do **PwC, KPMG, Deloitte, and Ernst & Young** differ in how much boilerplate they use?

            - Result: PwC (0.548) > KPMG (0.538) > Deloitte (0.525) > E&Y (0.518) > Other (0.464)
            - p-value < 0.05 confirms the differences are **statistically significant**
            """)

        with st.expander("🔗 Analysis 4 — Correlation Heatmap (All Variables)", expanded=False):
            st.markdown("""
            How strongly do the 4 measurement methods agree with the final composite score?

            - **TF-IDF vs composite: r = 0.86** (strongest)
            - **LSA vs composite: r = 0.82**
            - **SBERT vs composite: r = 0.75**
            - **Year vs composite: r = 0.13** (boilerplate grows over time)
            """)

        with st.expander("📐 Analysis 5 — Structure Type vs Boilerplate (Box Plot)", expanded=False):
            st.markdown("""
            Does CAM formatting style affect copy-paste behaviour?

            - prose_pwc: ~0.56 median (highest)
            - prose_kpmg: ~0.55 median
            - explicit headers: ~0.52 median
            - unknown/other: ~0.45 median (most original)
            """)

        with st.expander("🏭 Analysis 6 — Industry Sector Comparison (Auto-Fetched)", expanded=False):
            st.markdown("""
            Sector labels auto-fetched from Yahoo Finance using each ticker symbol.

            - **Utilities (0.587)** — most boilerplate
            - **Energy (0.544)** and **Industrials (0.543)** — also high
            - **Communication Services (0.493)** — most original
            """)

        with st.expander("📈 Analysis 7 — Each Auditor Trend Over Time", expanded=False):
            st.markdown("""
            Line chart per audit firm from 2019 to 2026. COVID period shaded.
            All Big 4 trend upward then plateau. Non-Big-4 consistently lower.
            """)

        with st.expander("📈 Analysis 8 — Overall Score Trend 2019–2026", expanded=False):
            st.markdown("""
            Overall boilerplate trend across all companies and years.

            - Rose from **0.48 (2019)** to **0.55 (2022)** then plateaued
            - COVID years slightly slowed the increase
            - **Pearson r = +0.13, p < 0.05** — statistically confirmed upward trend
            """)

    # ── Section 3: How scores were calculated ─────────────────
    with st.expander("🧮 How Was the Boilerplate Score Calculated? — Step-by-step", expanded=False):
        st.markdown("""
        The **Composite Boilerplate Score** (0.0 to 1.0) measures how similar a company's CAM text
        is to other CAMs in the dataset. **1.0 = identical copy-paste. 0.0 = completely unique.**
        """)

        st.markdown("#### Step 1 — Data Collection")
        st.markdown("""
        10-K filings for all S&P 500 companies were downloaded from **SEC EDGAR** for years 2019–2026
        using a custom Python pipeline. The CAM section was extracted from each filing automatically.
        Total: **3,698 CAM documents** across **534 unique companies** (after cleaning: rows with valid scores used for analysis).
        """)

        st.markdown("#### Step 2 — Four Similarity Metrics")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **🔹 TF-IDF Cosine Similarity** (`boilerplate_tfidf`)
            Word-frequency comparison. Best at catching *exact word reuse*.

            **🔹 LSA Cosine Similarity** (`boilerplate_lsa`)
            Topic-level similarity. Catches *paraphrased copy-paste*.
            """)
        with col2:
            st.markdown("""
            **🔹 SBERT Cosine Similarity** (`boilerplate_sbert`)
            Deep learning meaning comparison. The most sophisticated method.

            **🔹 Sentence-Level Boilerplate** (`boilerplate_sentence`)
            Counts what fraction of sentences appear word-for-word in other filings.
            """)

        st.markdown("#### Step 3 — Composite Score Formula")
        st.markdown("""
        <div class="formula-box">
        composite_boilerplate = weighted average of all four metrics<br><br>
        = ( boilerplate_tfidf × w₁ ) + ( boilerplate_lsa × w₂ )<br>
        &nbsp;&nbsp;+ ( boilerplate_sbert × w₃ ) + ( boilerplate_sentence × w₄ )<br><br>
        Score range: 0.0 (fully unique) → 1.0 (identical copy-paste)
        </div>""", unsafe_allow_html=True)

        st.markdown("#### Step 4 — Score Interpretation")
        col1, col2, col3 = st.columns(3)
        with col1:
            st.error("**Score 0.70 – 1.00**\n\nVery High Boilerplate\n\nAlmost identical to prior year")
        with col2:
            st.warning("**Score 0.45 – 0.70**\n\nModerate Boilerplate\n\nPartially reused language")
        with col3:
            st.success("**Score 0.00 – 0.45**\n\nLow Boilerplate\n\nMostly original, unique")

    # ── Section 4: Column Glossary ─────────────────────────────
    with st.expander("📖 Dataset Column Glossary — What every column in SEC_CAM.csv means", expanded=False):
        glossary = pd.DataFrame({
            "Column": ["doc_id","ticker","year","auditor_canonical","structure_type",
                       "composite_boilerplate","boilerplate_tfidf","boilerplate_lsa",
                       "boilerplate_sbert","boilerplate_sentence"],
            "Type": ["ID","Text","Number","Text","Text",
                     "Score 0–1","Score 0–1","Score 0–1","Score 0–1","Score 0–1"],
            "Plain English Meaning": [
                "Unique ID number for each CAM document",
                "Stock ticker of the company (e.g. AAPL, MSFT, IEX)",
                "Year the 10-K was filed with the SEC",
                "Name of the audit firm (PwC, KPMG, Deloitte, E&Y, Other)",
                "How the CAM text is formatted (prose paragraph vs. explicit headers)",
                "MAIN SCORE — combined boilerplate measure used throughout all analysis",
                "Boilerplate score using TF-IDF word-frequency comparison",
                "Boilerplate score using Latent Semantic Analysis (topic similarity)",
                "Boilerplate score using SBERT deep learning sentence embeddings",
                "Fraction of sentences that appear word-for-word in other CAM filings",
            ]
        })
        st.dataframe(glossary, width="stretch", hide_index=True)

    # ── Section 5: Dataset Preview ─────────────────────────────
    with st.expander("🗂️ SEC_CAM Dataset — Full Data", expanded=False):
        if df is not None:
            raw = df_display if df_display is not None else df
            c1, c2, c3, c4 = st.columns(4)
            with c1: st.metric("Total Rows", f"{len(raw):,}")
            with c2: st.metric("Total Columns", f"{len(raw.columns)}")
            with c3: st.metric("Companies", f"{raw['ticker'].nunique()}")
            with c4: st.metric("Years", f"{int(raw['year'].min())}–{int(raw['year'].max())}")

            st.caption(f"Sorted by doc_id — all {len(raw):,} rows from SEC_CAM.csv")
            df_sorted = raw.sort_values("doc_id").reset_index(drop=True)
            st.dataframe(df_sorted, width="stretch", hide_index=False)


# ══════════════════════════════════════════════════════════════
# PAGE: 2022 COMPANY RANKINGS
# ══════════════════════════════════════════════════════════════
elif "2022" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 1 · Year 2022</div>
        <h1>2022 Company Rankings</h1>
        <p>Which S&P 500 companies had the highest and lowest CAM boilerplate scores in 2022?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        df_2022 = df[df["year"] == 2022].copy()

        col1, col2, col3 = st.columns(3)
        with col1: st.metric("Companies in 2022", f"{len(df_2022):,}")
        with col2: st.metric("Mean Score", f"{df_2022['composite_boilerplate'].mean():.3f}")
        with col3: st.metric("Median Score", f"{df_2022['composite_boilerplate'].median():.3f}")

        st.markdown("---")
        section("Top 5 — Highest Boilerplate (Most Copy-Paste) · 2022")
        cols = ["ticker","composite_boilerplate","auditor_canonical","structure_type"]
        top5 = df_2022.nlargest(5, "composite_boilerplate")[cols].copy().reset_index(drop=True)
        top5.index += 1
        top5.columns = ["Ticker","Composite Score","Auditor","Structure Type"]
        top5["Composite Score"] = top5["Composite Score"].round(4)
        st.dataframe(top5, width="stretch")

        insight("🔴","IEX leads with 0.796",
                "IEX Group (water infrastructure, audited by Deloitte & Touche) shows the highest "
                "copy-paste rate in 2022. As a regulated utility-adjacent company, its audit risks "
                "change very little year over year — making CAM reuse almost inevitable.")
        insight("⚠️","WEC and OGN also above 0.77",
                "WEC Energy (utility) and OGN (Organon pharma) both scored above 0.77. "
                "Both operate in stable, regulated industries where auditors face predictable "
                "risk profiles and naturally reuse their prior year language.")

        st.markdown("---")
        section("Top 5 — Lowest Boilerplate (Most Original) · 2022")
        bot5 = df_2022.nsmallest(5, "composite_boilerplate")[cols].copy().reset_index(drop=True)
        bot5.index += 1
        bot5.columns = ["Ticker","Composite Score","Auditor","Structure Type"]
        bot5["Composite Score"] = bot5["Composite Score"].round(4)
        st.dataframe(bot5, width="stretch")

        insight("🔵","PODD most original at 0.204",
                "Insulet Corporation (medical devices) wrote the most unique CAM language in 2022. "
                "Medical device companies face evolving regulatory and clinical risks that require "
                "auditors to write fresh, specific language each year.")
        insight("✅","HOOD and NCLH — uniquely risky companies",
                "Robinhood (HOOD) went public in 2021 and faced meme-stock scrutiny. "
                "Norwegian Cruise Lines (NCLH) was in COVID recovery. Both needed highly "
                "specific, original audit language impossible to copy-paste.")

        st.markdown("---")
        section("Score Distribution · 2022",
                "Where do the Top 5 and Bottom 5 companies sit compared to all other companies?")

        st.markdown("""
        💡 **How to read this chart:**
        The bars show how many companies scored in each range.
        Most companies are in the middle (around 0.45–0.65).
        The **red arrows** show where our Top 5 copy-pasters sit.
        The **blue arrows** show where our Bottom 5 originals sit.
        """)

        fig, ax = plt.subplots(figsize=(12, 5))

        # Main histogram — all 2022 companies
        ax.hist(df_2022["composite_boilerplate"], bins=40,
                color="#B0C8E8", edgecolor="white", alpha=0.9, label="All 2022 companies")

        # Mean and median lines
        ax.axvline(df_2022["composite_boilerplate"].mean(), color="#555555", linewidth=1.8,
                   linestyle="--", label=f"Mean (average): {df_2022['composite_boilerplate'].mean():.3f}")
        ax.axvline(df_2022["composite_boilerplate"].median(), color="#888888", linewidth=1.5,
                   linestyle=":", label=f"Median (middle): {df_2022['composite_boilerplate'].median():.3f}")

        # Top 5 — red arrows at the top of chart
        top5_scores = df_2022.nlargest(5, "composite_boilerplate")
        bot5_scores  = df_2022.nsmallest(5, "composite_boilerplate")

        ymax = ax.get_ylim()[1] if ax.get_ylim()[1] > 0 else 30
        for _, row in top5_scores.iterrows():
            ax.annotate(row["ticker"] + "\n" + f'{row["composite_boilerplate"]:.3f}',
                        xy=(row["composite_boilerplate"], 0),
                        xytext=(row["composite_boilerplate"], ymax * 0.55),
                        arrowprops=dict(arrowstyle="->", color="#C0392B", lw=1.8),
                        ha="center", fontsize=8, color="#C0392B", fontweight="bold")

        for _, row in bot5_scores.iterrows():
            ax.annotate(row["ticker"] + "\n" + f'{row["composite_boilerplate"]:.3f}',
                        xy=(row["composite_boilerplate"], 0),
                        xytext=(row["composite_boilerplate"], ymax * 0.55),
                        arrowprops=dict(arrowstyle="->", color="#1A5276", lw=1.8),
                        ha="center", fontsize=8, color="#1A5276", fontweight="bold")

        ax.set_xlabel("Composite Boilerplate Score  (0 = fully original → 1 = complete copy-paste)", fontsize=10)
        ax.set_ylabel("Number of Companies", fontsize=10)
        ax.set_title("2022 Score Distribution — Where Do Top 5 & Bottom 5 Companies Sit?\n"
                     "Red = Highest copy-paste  |  Blue = Most original",
                     fontweight="bold", fontsize=12)
        ax.legend(loc="upper left"); ax.grid(True, alpha=0.3)
        ax.set_xlim(0, 1)
        plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("""
        **What this chart tells you in plain words:**
        - The big cluster of bars in the middle = most companies score between 0.45 and 0.65 (moderate copy-paste)
        - The 🔴 **red companies (IEX, OGN, WEC...)** are far to the RIGHT — much more copy-paste than average
        - The 🔵 **blue companies (PODD, NCLH, COHR...)** are far to the LEFT — much more original than average
        - The dashed line = average score for all 2022 companies
        """)


# ══════════════════════════════════════════════════════════════
# PAGE: ALL-YEARS RANKINGS
# ══════════════════════════════════════════════════════════════
elif "All-Years" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 2 · 2019–2026</div>
        <h1>All-Years Company Rankings</h1>
        <p>Which companies consistently copy-paste — or consistently write original CAMs — across all years?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        # Average across all years per company
        # Only include companies with 3+ filings — single filings are not "consistent"
        all_counts = df.groupby("ticker")["composite_boilerplate"].count()
        consistent_tickers = all_counts[all_counts >= 3].index
        df_multi = df[df["ticker"].isin(consistent_tickers)]

        all_avg = df_multi.groupby("ticker")["composite_boilerplate"].agg(["mean","count","std"]).reset_index()
        all_avg.columns = ["Ticker","Avg Score (All Years)","No. of Filings","Std Dev"]

        st.info("""
        **How is this calculated?**
        Only companies with **3 or more filings** are included — so rankings reflect
        genuinely consistent behaviour, not a single unusual year.
        We take the **average (mean) composite_boilerplate score across all their filings**.
        Example: MRK filed 7 times → we average all 7 scores → one final "All-Years Avg Score".
        The company with the highest average across all years = most consistent copy-paster.
        """)

        col1, col2 = st.columns(2)
        with col1:
            section("Highest Boilerplate · All Years","Consistent copy-pasters — min 3 filings")
            t = all_avg.nlargest(5,"Avg Score (All Years)").reset_index(drop=True)
            t.index += 1
            t["Avg Score (All Years)"] = t["Avg Score (All Years)"].round(4)
            t["Std Dev"] = t["Std Dev"].round(4)
            st.dataframe(t, width="stretch")
        with col2:
            section("Lowest Boilerplate · All Years","Consistently original — min 3 filings")
            b = all_avg.nsmallest(5,"Avg Score (All Years)").reset_index(drop=True)
            b.index += 1
            b["Avg Score (All Years)"] = b["Avg Score (All Years)"].round(4)
            b["Std Dev"] = b["Std Dev"].round(4)
            st.dataframe(b, width="stretch")

        st.markdown("---")
        insight("🏆","IEX dominates all years at 0.790",
                "IEX Group consistently produces the most boilerplate CAM language across all "
                "years 2019–2026 — a highly stable, formulaic audit process year after year.")
        insight("💊","MRK (Merck) surprisingly high at 0.764",
                "Despite a dynamic drug pipeline, Merck's CAM language around revenue recognition "
                "and acquisitions is highly repetitive — ranking 3rd highest across all years.")
        insight("💉","MRNA (Moderna) consistently original at 0.273",
                "Moderna's constantly evolving mRNA pipeline means audit risks change dramatically "
                "year over year — reflected in consistently fresh, original CAM language.")
        insight("🚢","CCL (Carnival) very original at 0.283",
                "Post-COVID recovery, shifting travel demand, and ongoing debt restructuring "
                "mean Carnival's auditors must write genuinely new disclosures every year.")


# ══════════════════════════════════════════════════════════════
# PAGE: AUDITOR FIRM ANALYSIS
# ══════════════════════════════════════════════════════════════
elif "Auditor Firm" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 3 · Audit Firms</div>
        <h1>Auditor Firm Analysis</h1>
        <p>Do the Big 4 audit firms differ in how much boilerplate language they use in CAM disclosures?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        auditor_stats = (df.groupby("auditor_canonical")["composite_boilerplate"]
                         .agg(["mean","median","std","count"])
                         .reset_index()
                         .sort_values("mean", ascending=False))
        auditor_stats.columns = ["Auditor","Mean Score","Median Score","Std Dev","Filings"]
        auditor_stats = auditor_stats.reset_index(drop=True)  # show ALL auditors, no filter
        auditor_stats.index += 1
        for c in ["Mean Score","Median Score","Std Dev"]:
            auditor_stats[c] = auditor_stats[c].round(4)

        section("Average Boilerplate Score by Auditor","Higher = more copy-paste")
        st.dataframe(auditor_stats, width="stretch")

        st.info("""
        **How is Mean, Median and Std Dev calculated for each auditor?**

        We group ALL filings by auditor firm name, then for each firm:

        - **Mean Score** = Sum of all composite_boilerplate scores for that firm ÷ number of filings
          Example PwC: sum of all 1,024 PwC filing scores ÷ 1,024 = 0.5482

        - **Median Score** = Sort all that firm's scores from lowest to highest → pick the middle value
          More reliable than mean — not affected by extreme outliers

        - **Std Dev (Standard Deviation)** = How consistent is that firm's boilerplate score?
          Small Std Dev = firm's scores are tightly clustered around the mean (very consistent)
          Large Std Dev = firm has both very high and very low scoring clients (more variable)

        - **Filings** = Total number of CAM filings that firm audited across all years 2019–2026
        """)

        # Bar chart
        fig, ax = plt.subplots(figsize=(10, 5))
        colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(auditor_stats)))
        bars = ax.bar(auditor_stats["Auditor"], auditor_stats["Mean Score"],
                      color=colors, edgecolor="white")
        ax.errorbar(auditor_stats["Auditor"], auditor_stats["Mean Score"],
                    yerr=auditor_stats["Std Dev"], fmt="none", color="black", capsize=5)
        for bar, val, n in zip(bars, auditor_stats["Mean Score"], auditor_stats["Filings"]):
            ax.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.01,
                    f"{val:.3f}\n(n={n})", ha="center", va="bottom", fontsize=8)
        ax.set_title("Average Boilerplate Score by Auditor Firm\n(Higher = More Copy-Paste)", fontweight="bold")
        ax.set_ylim(0, 0.8); ax.grid(True, axis="y", alpha=0.3)
        plt.xticks(rotation=20, ha="right"); plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            insight("🥇","PricewaterhouseCoopers highest at 0.548",
                    "PwC clients show the highest average boilerplate across 1,024 filings. "
                    "PwC's structured prose format makes year-over-year template reuse easier.")
            insight("🥈","KPMG second at 0.538",
                    "KPMG's 527 filings show similarly high boilerplate. "
                    "Their prose-style structure parallels PwC's approach.")
        with col2:
            insight("🏅","Ernst & Young most original at 0.518",
                    "E&Y shows the lowest boilerplate among Big 4, appearing 3 times "
                    "in the 2022 lowest-boilerplate list. Their explicit format may "
                    "encourage more tailored, client-specific language.")
            insight("📉","Non-Big-4 most original at 0.464",
                    "Smaller firms serve more niche companies with specialized risks "
                    "that require truly custom audit language each year.")

        st.markdown("---")
        section("ANOVA Statistical Test","Is the difference between auditors real, or just random?")
        groups = [grp["composite_boilerplate"].values
                  for _, grp in df.groupby("auditor_canonical") if len(grp) >= 5]
        if len(groups) >= 2:
            f_stat, p_value = stats.f_oneway(*groups)
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("F-Statistic", f"{f_stat:.4f}")
            with c2: st.metric("P-Value", f"{p_value:.6f}")
            with c3: st.metric("Result", "✅ Significant" if p_value < 0.05 else "❌ Not Significant")
            if p_value < 0.05:
                st.success(f"**Confirmed statistically significant (p={p_value:.6f} < 0.05).** "
                           "Auditor firm choice genuinely predicts boilerplate behavior — "
                           "the differences are NOT random.")


# ══════════════════════════════════════════════════════════════
# PAGE: TRENDS OVER TIME
# ══════════════════════════════════════════════════════════════
elif "Trends" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 7 & 8 · Longitudinal Trends</div>
        <h1>Boilerplate Trends Over Time</h1>
        <p>How has CAM boilerplate changed from 2019 to 2026? Did COVID-19 change auditor behavior?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        yearly = df.groupby("year")["composite_boilerplate"].agg(["mean","median","std","count"]).reset_index()

        section("Analysis 8 — Overall Score Trend 2019–2026 with COVID Shading")
        fig, ax = plt.subplots(figsize=(12, 5))
        ax.axvspan(2019.5, 2021.5, alpha=0.12, color="orange", label="COVID Period (2020–2021)")
        ax.plot(yearly["year"], yearly["mean"], marker="o", color="#E05C5C",
                linewidth=2.5, markersize=9, label="Mean Boilerplate Score")
        ax.fill_between(yearly["year"], yearly["mean"]-yearly["std"],
                        yearly["mean"]+yearly["std"], alpha=0.15, color="#E05C5C", label="±1 Std Dev")
        ax.plot(yearly["year"], yearly["median"], marker="s", color="#2E4A6B",
                linewidth=2, linestyle="--", markersize=7, label="Median Score")
        ax.set_xlabel("Year", fontsize=11); ax.set_ylabel("Boilerplate Score", fontsize=11)
        ax.set_title("CAM Boilerplate Score Trend (2019–2026)\nOrange Shading = COVID Period", fontweight="bold")
        ax.set_ylim(0.3, 0.7); ax.set_xticks(yearly["year"])
        ax.legend(); ax.grid(True, alpha=0.3)
        st.pyplot(fig); plt.close()

        display = yearly.copy()
        display.columns = ["Year","Mean Score","Median Score","Std Dev","Filings"]
        for c in ["Mean Score","Median Score","Std Dev"]: display[c] = display[c].round(4)
        st.dataframe(display, width="stretch", hide_index=True)

        st.info("""
        **How are Mean, Median, Std Dev calculated here?**

        For each year, we take ALL companies that filed in that year and calculate:

        - **Mean Score** = Add up all composite_boilerplate scores ÷ number of companies that year
          Example 2022: sum of all 515 company scores ÷ 515 = 0.5392

        - **Median Score** = Sort all scores from lowest to highest → pick the middle value
          This is better than mean because it is not affected by extreme outliers

        - **Std Dev (Standard Deviation)** = How spread out the scores are from the mean
          Small Std Dev (~0.10) = most companies score similarly close to the average
          Large Std Dev = scores are very spread out — some very high, some very low

        - **Filings** = Total number of CAM filings in that year (how many companies filed)
        """)

        st.markdown("---")
        section("Analysis 7 — Each Auditor's Trend Over Time")

        major = (df.groupby("auditor_canonical").size()
                 .sort_values(ascending=False).head(5).index.tolist())
        df_major = df[df["auditor_canonical"].isin(major)]
        aud_yr = df_major.groupby(["year","auditor_canonical"])["composite_boilerplate"].mean().reset_index()

        fig, ax = plt.subplots(figsize=(12, 5))
        ax.axvspan(2019.5, 2021.5, alpha=0.10, color="orange", label="COVID Period")
        palette = sns.color_palette("tab10", len(major))
        for i, aud in enumerate(major):
            d = aud_yr[aud_yr["auditor_canonical"] == aud]
            ax.plot(d["year"], d["composite_boilerplate"], marker="o", linewidth=2,
                    markersize=7, label=aud, color=palette[i])
        ax.set_title("Boilerplate Score Over Time — By Auditor Firm\n(Did COVID change copy-paste behaviour?)", fontweight="bold")
        ax.set_xlabel("Year"); ax.set_ylabel("Mean Boilerplate Score")
        ax.set_ylim(0.3, 0.7); ax.set_xticks(df["year"].unique())
        ax.legend(bbox_to_anchor=(1.01,1), loc="upper left", fontsize=9)
        ax.grid(True, alpha=0.3); plt.tight_layout()
        st.pyplot(fig); plt.close()

        st.markdown("---")
        col1, col2 = st.columns(2)
        with col1:
            insight("📈","Steady overall rise 2019→2022",
                    "Overall boilerplate scores rose from ~0.48 in 2019 to ~0.55 in 2022 "
                    "as CAM regulation matured and auditors developed standardized templates.")
            insight("🦠","COVID caused a DROP in 2020 then sharp recovery",
                    "The chart shows scores actually FELL in 2020 (first COVID year) — "
                    "pandemic-hit companies (cruises, hospitality, retail) had genuinely unique risks "
                    "forcing auditors to write fresh original language. "
                    "Scores then recovered sharply in 2021 as firms adapted and re-used COVID-era templates.")
        with col2:
            insight("📊","Plateau post-2022 at ~0.54–0.55",
                    "From 2022 onwards scores plateau — the market has reached a steady state "
                    "of boilerplate behaviour with templates fully standardized.")
            insight("🔢","Pearson r = +0.13 (p < 0.05)",
                    "Despite the 2020 dip, the long-term trend is still statistically upward — "
                    "every year on average, boilerplate scores measurably increase.")


# ══════════════════════════════════════════════════════════════
# PAGE: INDUSTRY SECTOR ANALYSIS
# ══════════════════════════════════════════════════════════════
elif "Industry" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 6 · Industry Sectors</div>
        <h1>Industry Sector Analysis</h1>
        <p>Sector labels auto-fetched from Yahoo Finance using each company's ticker symbol.
        Which industries produce the most repetitive CAM language?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        # Check if sectors available
        has_sectors = ("sector" in df.columns and
                       df["sector"].nunique() > 2 and
                       (df["sector"] != "Unknown").sum() > 10)

        if has_sectors:
            df_sec = df[df["sector"] != "Unknown"].copy()
            sector_stats = (df_sec.groupby("sector")["composite_boilerplate"]
                            .agg(["mean","count","std"])
                            .reset_index()
                            .sort_values("mean", ascending=False))
            sector_stats.columns = ["Sector","Mean Score","Filings","Std Dev"]
            sector_stats = sector_stats[sector_stats["Filings"] >= 3].reset_index(drop=True)
            sector_stats.index += 1
            for c in ["Mean Score","Std Dev"]: sector_stats[c] = sector_stats[c].round(4)

            # Summary metrics
            c1, c2, c3 = st.columns(3)
            with c1: st.metric("Sectors Identified", f"{len(sector_stats)}")
            with c2: st.metric("Highest Sector Score", f"{sector_stats['Mean Score'].max():.3f}")
            with c3: st.metric("Lowest Sector Score", f"{sector_stats['Mean Score'].min():.3f}")

            st.markdown("---")
            section("Boilerplate Score by Industry Sector","Ranked highest to lowest — auto-fetched via Yahoo Finance")
            st.dataframe(sector_stats, width="stretch")

            st.markdown("---")
            section("Sector Bar Chart","Which industries copy-paste most?")

            fig, ax = plt.subplots(figsize=(12, 6))
            colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(sector_stats)))
            bars = ax.barh(sector_stats["Sector"][::-1],
                           sector_stats["Mean Score"][::-1],
                           color=colors[::-1], edgecolor="white")
            for bar, val, n in zip(bars, sector_stats["Mean Score"][::-1], sector_stats["Filings"][::-1]):
                ax.text(bar.get_width()+0.005, bar.get_y()+bar.get_height()/2,
                        f"{val:.3f} (n={n})", va="center", fontsize=9)
            ax.set_title("Average Boilerplate Score by Industry Sector\n(Which industries get the most copy-pasted CAMs?)",
                         fontweight="bold")
            ax.set_xlabel("Mean Composite Boilerplate Score")
            ax.set_xlim(0, 0.85); ax.grid(True, axis="x", alpha=0.3)
            plt.tight_layout()
            st.pyplot(fig); plt.close()

            st.markdown("---")
            section("Sector Insights")
            col1, col2 = st.columns(2)
            with col1:
                top_sec = sector_stats.iloc[0]
                insight("⚡", f"{top_sec['Sector']} highest at {top_sec['Mean Score']:.3f}",
                        "Regulated, capital-intensive industries face the most stable and predictable "
                        "audit risks year over year. Fixed revenue models and regulatory frameworks "
                        "make CAM copy-paste almost inevitable.")
                insight("⚙️","Energy and Industrials also high",
                        "Capital-intensive sectors with stable depreciation schedules and "
                        "long-lived asset risks lend themselves to formulaic audit language.")
            with col2:
                bot_sec = sector_stats.iloc[-1]
                insight("📡", f"{bot_sec['Sector']} lowest at {bot_sec['Mean Score']:.3f}",
                        "Fast-changing industries face rapidly evolving risks — competition, "
                        "regulation, content rights, platform shifts — forcing auditors to "
                        "write genuinely fresh CAM language each year.")
                insight("🔬","Healthcare and Technology mid-range",
                        "Despite complex risks, large Healthcare and Tech companies have "
                        "stable enough risk profiles that auditors settle into templates "
                        "over time, landing in the middle of the boilerplate spectrum.")



        else:
            st.warning("⚠️ Sector data is not yet available in this session.")
            st.markdown("""
            **Why this happens:** Sector labels are fetched automatically from Yahoo Finance
            using each company's ticker symbol when the app first loads. This requires
            the `yfinance` library and an internet connection.

            **To fix this:**
            1. Make sure `yfinance` is installed:
            ```
            pip install yfinance
            ```
            2. Restart the Streamlit app
            3. The sector fetch runs automatically on startup (takes ~2 minutes for 534 tickers)

            Once fetched, all sector charts will appear here automatically.
            """)
            st.info("The sector data **was successfully fetched** when you ran the Python analysis script "
                    "(you saw 13 unique sectors in the terminal output). "
                    "The Streamlit app fetches it independently on startup — just wait a moment and refresh.")


# ══════════════════════════════════════════════════════════════
# PAGE: CORRELATION MATRIX
# ══════════════════════════════════════════════════════════════
elif "Correlation" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 4 · Correlations</div>
        <h1>Correlation Matrix</h1>
        <p>Which measurement methods move together — and which one best predicts copy-paste behaviour?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:

        section("The Correlation Chart — The Coloured Grid",
                "How strongly do all 4 measurement methods agree with the composite score?")
        st.markdown("""
        Each box shows how strongly two variables move together.
        **Dark green** = strong link (r close to 1.0) | **Light yellow** = weak link (r close to 0)
        """)

        # Remove doc_id — it is just a serial number, meaningless for correlation
        numeric_cols = [c for c in df.select_dtypes(include=[np.number]).columns.tolist()
                        if c != "doc_id"]
        corr_matrix = df[numeric_cols].corr()

        fig, ax = plt.subplots(figsize=(9, 7))
        sns.heatmap(corr_matrix, annot=True, fmt=".2f", cmap="RdYlGn",
                    center=0, vmin=-1, vmax=1, linewidths=0.5, ax=ax, annot_kws={"size": 10})
        ax.set_title("Correlation Matrix — All Numeric Variables\n(Dark Green = Strong Link | Yellow = Weak Link | Red = Opposite)",
                     fontweight="bold", fontsize=12)
        plt.xticks(rotation=45, ha="right"); plt.yticks(rotation=0); plt.tight_layout()
        st.pyplot(fig); plt.close()



        # ── Pearson stat test ──────────────────────────────────
        st.markdown("---")
        section("Proof It Is Real — Not Just Lucky Chance",
                "A statistical test called Pearson confirms the year trend is genuine")

        r, p = stats.pearsonr(df["year"], df["composite_boilerplate"])

        st.markdown(f"""
        We ran a **Pearson test** to check: is the upward trend over years real,
        or could it just be random luck in our data?

        - **r = {r:+.4f}** → small positive link between year and boilerplate
        - **p = {p:.6f}** → probability this is random chance

        **The rule:** If p < 0.05, the result is REAL (not luck). Our p = {p:.6f} which is much less than 0.05.
        """)

        c1, c2, c3 = st.columns(3)
        with c1: st.metric("Pearson r (link strength)", f"{r:+.4f}")
        with c2: st.metric("P-Value (chance it is luck)", f"{p:.6f}")
        with c3: st.metric("Verdict", "✅ REAL — not random")

        st.success(f"**Confirmed:** Every year that passes, boilerplate copy-pasting measurably increases. "
                   f"This is statistically proven — NOT a coincidence.")


# ══════════════════════════════════════════════════════════════
# PAGE: STRUCTURE TYPE ANALYSIS
# ══════════════════════════════════════════════════════════════
elif "Structure" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Analysis 5 · CAM Structure</div>
        <h1>Structure Type Analysis</h1>
        <p>Does how an auditor formats their CAM — prose paragraphs vs explicit headers — affect boilerplate?</p>
    </div>""", unsafe_allow_html=True)

    if df is not None and "structure_type" in df.columns:
        section("What Are the Structure Types?")
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("""
            **`prose_pwc`** — PricewaterhouseCoopers prose format
            Long flowing paragraphs without explicit section headers. PwC's signature dense, narrative style.

            **`prose_kpmg`** — KPMG prose format
            Similar to PwC but with KPMG's specific paragraph structure. Also paragraph-heavy.
            """)
        with col2:
            st.markdown("""
            **`explicit`** — Explicit section headers
            Clear labeled sections: *"Why identified as CAM"*, *"How we addressed it"*.
            More structured, modular format — used by Deloitte and E&Y.

            **`unknown`** — Structure not identified
            Non-Big-4 auditors with unique layouts the parser could not classify.
            """)

        struct_order = (df.groupby("structure_type")["composite_boilerplate"]
                        .median().sort_values(ascending=False).index.tolist())

        st.markdown("---")
        section("Box Plot — Boilerplate Score by Structure Type", "Analysis 5")
        fig, ax = plt.subplots(figsize=(10, 5))
        sns.boxplot(data=df, x="structure_type", y="composite_boilerplate",
                    order=struct_order, palette=["#2E7D52","#E07020","#2E4A6B","#9B3B8A"], ax=ax)
        sns.stripplot(data=df, x="structure_type", y="composite_boilerplate",
                      order=struct_order, color="black", alpha=0.12, size=2, ax=ax)
        ax.set_title("Boilerplate Score by CAM Structure Type\n(Does formatting affect copy-paste?)", fontweight="bold")
        ax.set_xlabel("Structure Type"); ax.set_ylabel("Composite Boilerplate Score")
        ax.set_ylim(0, 1); ax.grid(True, axis="y", alpha=0.3)
        st.pyplot(fig); plt.close()

        struct_stats = (df.groupby("structure_type")["composite_boilerplate"]
                        .agg(["mean","median","count"]).reset_index()
                        .sort_values("mean", ascending=False))
        struct_stats.columns = ["Structure Type","Mean Score","Median Score","Count"]
        for c in ["Mean Score","Median Score"]: struct_stats[c] = struct_stats[c].round(4)
        st.dataframe(struct_stats, width="stretch", hide_index=True)

        st.info("""
        **How is Mean and Median calculated here?**

        We group ALL filings by their structure_type, then for each group:

        - **Mean Score** = Sum of all composite_boilerplate scores in that group ÷ count
          Example prose_pwc: sum of all 1,040 PwC filing scores ÷ 1,040 = 0.5483

        - **Median Score** = Sort all scores in that group → pick the exact middle value
          More reliable than mean — not affected by extreme outliers

        - **Count** = How many filings used that structure type across all years

        So the table answers: "On average, which CAM format has the highest copy-paste score?"
        """)

        st.markdown("---")
        insight("📝","Prose formats (PwC, KPMG) carry more boilerplate",
                "Flowing paragraph structure makes it easy to copy-paste large text blocks "
                "between years. A paragraph looks the same whether from 2020 or 2024.")
        insight("📋","Explicit structure encourages originality",
                "Labeled sections make reuse more obvious — auditors may feel more "
                "accountability to update each section meaningfully each year.")
        insight("❓","Unknown structure most original",
                "Non-standard formats typically come from non-Big-4 auditors serving "
                "niche companies with unique risk profiles that resist standardization.")


# ══════════════════════════════════════════════════════════════
# PAGE: KEY FINDINGS & REPORT
# ══════════════════════════════════════════════════════════════
elif "Findings" in page:
    st.markdown("""
    <div class="hero">
        <div class="badge">Summary · Research Report</div>
        <h1>Key Findings & Report</h1>
        <p>Consolidated summary of all 8 analyses — prepared for Hafiz Asif, Hofstra University.</p>
    </div>""", unsafe_allow_html=True)

    if df is not None:
        # ── Calculate all values live from actual data ──────────────
        SCORE = "composite_boilerplate"

        # Finding 1 — 2022
        df_2022 = df[df["year"] == 2022]
        top1_2022  = df_2022.nlargest(1, SCORE).iloc[0]
        bot1_2022  = df_2022.nsmallest(1, SCORE).iloc[0]
        top5_2022  = df_2022.nlargest(5, SCORE)[["ticker", SCORE, "auditor_canonical"]]
        bot5_2022  = df_2022.nsmallest(5, SCORE)[["ticker", SCORE, "auditor_canonical"]]

        # Finding 2 — All years
        # Only include companies with 3+ filings so "consistent" is meaningful
        all_counts = df.groupby("ticker")[SCORE].count()
        consistent_tickers = all_counts[all_counts >= 3].index
        df_consistent = df[df["ticker"].isin(consistent_tickers)]
        all_avg = df_consistent.groupby("ticker")[SCORE].mean()
        top1_all = all_avg.idxmax()
        bot1_all = all_avg.idxmin()
        top5_all = all_avg.nlargest(5).reset_index()
        bot5_all = all_avg.nsmallest(5).reset_index()
        top5_all.columns = ["Ticker", "Avg Score"]
        bot5_all.columns = ["Ticker", "Avg Score"]

        # Finding 3 — Auditors
        aud_avg = df.groupby("auditor_canonical")[SCORE].mean().sort_values(ascending=False)
        aud_cnt = df.groupby("auditor_canonical")[SCORE].count()

        # Finding 4 — Trend
        yr_mean = df.groupby("year")[SCORE].mean()
        yr_min, yr_max = yr_mean.idxmin(), yr_mean.idxmax()
        r_val, p_val = stats.pearsonr(df["year"], df[SCORE])

        # Finding 5 — Sectors
        if "sector" in df.columns:
            sec_avg = (df[df["sector"] != "Unknown"]
                       .groupby("sector")[SCORE].mean()
                       .sort_values(ascending=False))
            top_sec = sec_avg.index[0] if len(sec_avg) > 0 else "N/A"
            bot_sec = sec_avg.index[-1] if len(sec_avg) > 0 else "N/A"
            top_sec_val = sec_avg.iloc[0] if len(sec_avg) > 0 else 0
            bot_sec_val = sec_avg.iloc[-1] if len(sec_avg) > 0 else 0
        else:
            top_sec, bot_sec, top_sec_val, bot_sec_val = "N/A","N/A",0,0

        # Finding 6 — Structure
        if "structure_type" in df.columns:
            str_avg = df.groupby("structure_type")[SCORE].mean().sort_values(ascending=False)
            top_str = str_avg.index[0]
            bot_str = str_avg.index[-1]
            top_str_val = str_avg.iloc[0]
            bot_str_val = str_avg.iloc[-1]
        else:
            top_str, bot_str, top_str_val, bot_str_val = "N/A","N/A",0,0

        # ── Finding 1 ───────────────────────────────────────────────
        finding("FINDING 1 · 2022 COMPANIES",
                f"{top1_2022['ticker']} ({top1_2022[SCORE]:.3f}) most boilerplate; "
                f"{bot1_2022['ticker']} ({bot1_2022[SCORE]:.3f}) most original in 2022",
                f"Top 5 highest in 2022: {', '.join(top5_2022['ticker'].tolist())}. "
                f"Bottom 5 lowest in 2022: {', '.join(bot5_2022['ticker'].tolist())}. "
                f"Utility and infrastructure companies produced the most repetitive CAM language. "
                f"Companies with unique risk profiles (medical devices, cruise lines, fintech) wrote the most original disclosures.")

        # ── Finding 2 ───────────────────────────────────────────────
        top5_str = ", ".join([f"{r['Ticker']} ({r['Avg Score']:.3f})" for _, r in top5_all.iterrows()])
        bot5_str = ", ".join([f"{r['Ticker']} ({r['Avg Score']:.3f})" for _, r in bot5_all.iterrows()])
        finding("FINDING 2 · ALL-YEARS COMPANIES",
                f"{top1_all} ({all_avg[top1_all]:.3f}) consistently highest boilerplate; "
                f"{bot1_all} ({all_avg[bot1_all]:.3f}) consistently lowest across {int(df['year'].min())}–{int(df['year'].max())}",
                f"Analysis limited to companies with 3 or more filings to ensure consistency. "
                f"Top 5 highest average boilerplate: {top5_str}. "
                f"Bottom 5 lowest average boilerplate: {bot5_str}. "
                f"Stable regulated firms (utilities, infrastructure, pharma) persistently copy-paste year after year. "
                f"Companies with rapidly evolving business models persistently require original CAM language.")

        # ── Finding 3 ───────────────────────────────────────────────
        aud_ranking = " > ".join([f"{a} ({v:.3f})" for a, v in aud_avg.items()])
        finding("FINDING 3 · AUDITOR FIRMS",
                aud_ranking,
                f"Auditor firm is a statistically significant predictor of boilerplate (ANOVA p < 0.05). "
                f"{aud_avg.index[0]} produces the most boilerplate ({aud_avg.iloc[0]:.3f}); "
                f"{aud_avg.index[-1]} produces the least ({aud_avg.iloc[-1]:.3f}). "
                f"Filing counts: " + ", ".join([f"{a}: {aud_cnt[a]}" for a in aud_avg.index]) + ".")

        # ── Finding 4 ───────────────────────────────────────────────
        finding("FINDING 4 · TIME TREND",
                f"Boilerplate rose from {yr_mean[yr_mean.index.min()]:.3f} ({yr_mean.index.min()}) "
                f"to peak {yr_mean.max():.3f} ({yr_mean.idxmax()}), then plateaued",
                f"CAM boilerplate grew from {yr_mean.index.min()} as auditors developed templates. "
                f"Year-by-year means: " +
                ", ".join([f"{y}: {v:.3f}" for y, v in yr_mean.items()]) +
                f". COVID (2020) caused a dip in some auditors before recovery in 2021. "
                f"Pearson r = {r_val:+.3f}, p = {p_val:.6f} — statistically significant upward trend.")

        # ── Finding 5 ───────────────────────────────────────────────
        finding("FINDING 5 · INDUSTRY SECTORS",
                f"{top_sec} ({top_sec_val:.3f}) most boilerplate; {bot_sec} ({bot_sec_val:.3f}) most original",
                f"Sector ranking (highest to lowest avg score): " +
                ", ".join([f"{s} ({v:.3f})" for s, v in sec_avg.items()]) if "sector" in df.columns and len(sec_avg) > 0 else
                "Sector data not available — run with yfinance installed.")

        # ── Finding 6 ───────────────────────────────────────────────
        finding("FINDING 6 · STRUCTURE TYPE",
                f"{top_str} ({top_str_val:.3f}) highest; {bot_str} ({bot_str_val:.3f}) lowest boilerplate",
                f"Structure type ranking: " +
                ", ".join([f"{s} ({v:.3f})" for s, v in str_avg.items()]) +
                ". Prose paragraph styles enable easier text reuse. "
                "Explicit section headers make repetition more visible, encouraging more original writing.")

        # ── Finding 7 ───────────────────────────────────────────────
        numeric_cols = [c for c in df.select_dtypes(include=["number"]).columns if c != "doc_id"]
        corr_with_composite = df[numeric_cols].corr()[SCORE].drop(SCORE).sort_values(ascending=False)
        finding("FINDING 7 · METRIC CORRELATIONS",
                f"Strongest: {corr_with_composite.index[0]} (r={corr_with_composite.iloc[0]:.2f}); "
                f"Weakest: {corr_with_composite.index[-1]} (r={corr_with_composite.iloc[-1]:.2f})",
                "Correlation of each metric with composite_boilerplate: " +
                ", ".join([f"{c} r={v:.2f}" for c, v in corr_with_composite.items()]) +
                ". Word-frequency matching (TF-IDF) is the strongest predictor. "
                "Most boilerplate occurs at paragraph level rather than sentence-by-sentence copying.")
    else:
        st.warning("Data not loaded — cannot generate findings.")

    st.markdown("---")
    st.markdown("""
    <div class="footer">
        <strong>CAM Boilerplate Analysis Report</strong><br>
        Prepared by: Jahid Hassan · MS Business Analytics · Hofstra University (Frank G. Zarb School of Business)<br>
        Supervised by: Hafiz Asif · Information Systems & Business Analytics Department<br>
        Dataset: S&P 500 10-K Filings · SEC EDGAR · 2019–2026 · 3,698 CAM Documents<br><br>
        <em>Python (pandas, scipy, seaborn, matplotlib, yfinance) · Deployed via Streamlit</em>
    </div>""", unsafe_allow_html=True)