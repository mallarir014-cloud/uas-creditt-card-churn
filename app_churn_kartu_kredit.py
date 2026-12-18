# Aplikasi Streamlit UAS - Segmentasi & Prediksi Churn Nasabah Kartu Kredit
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
    silhouette_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

# ==========================================================
# KONFIGURASI HALAMAN & TEMA UNGU-INDIGO (TANPA SIDEBAR)
# ==========================================================
st.set_page_config(
    page_title="Credit Card Churn & Segmentation",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Palet warna khas aplikasi ini (Royal Indigo, Violet, Rose, Emerald, Amber)
CLR_PRIMARY = "#5B21B6"   # Deep Violet
CLR_INDIGO = "#4338CA"    # Royal Indigo
CLR_CHURN = "#E11D48"     # Rose / Crimson (Attrited)
CLR_STAY = "#059669"      # Emerald (Existing)
CLR_AMBER = "#D97706"     # Amber
CLR_SLATE = "#64748B"     # Slate Gray
CLUSTER_PALETTE = ["#5B21B6", "#E11D48", "#059669", "#D97706", "#0284C7"]

sns.set_theme(
    style="ticks",
    rc={
        "axes.facecolor": "#FAF8FF",
        "figure.facecolor": "#FFFFFF",
        "axes.edgecolor": "#CBD5E1",
        "grid.color": "#E2E8F0",
        "axes.labelcolor": "#1E1B4B",
        "xtick.color": "#334155",
        "ytick.color": "#334155",
        "text.color": "#1E1B4B",
    },
)

st.markdown(
    """
    <style>
    .hero-box {
        background: linear-gradient(125deg, #1E1B4B 0%, #3730A3 55%, #6D28D9 100%);
        padding: 1.6rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.2rem;
        color: #FFFFFF;
        box-shadow: 0 8px 24px rgba(49, 46, 129, 0.25);
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.16);
        color: #EDE9FE;
        font-size: 0.78rem;
        font-weight: 600;
        padding: 0.25rem 0.7rem;
        border-radius: 999px;
        letter-spacing: 0.04em;
        margin-bottom: 0.5rem;
    }
    .hero-title {
        margin: 0.15rem 0 0.35rem 0;
        font-size: 1.85rem;
        font-weight: 800;
        color: #FFFFFF;
        line-height: 1.2;
    }
    .hero-sub {
        margin: 0;
        font-size: 0.96rem;
        color: #E0E7FF;
    }
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-left: 5px solid #5B21B6;
        border-radius: 12px;
        padding: 0.95rem 1.15rem;
        box-shadow: 0 2px 8px rgba(15, 23, 42, 0.05);
        margin-bottom: 0.6rem;
    }
    .kpi-label {
        font-size: 0.8rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.2rem;
    }
    .kpi-value {
        font-size: 1.65rem;
        font-weight: 800;
        color: #1E1B4B;
        line-height: 1.15;
    }
    .kpi-sub {
        font-size: 0.78rem;
        color: #475569;
        margin-top: 0.25rem;
    }
    .result-banner {
        border-radius: 14px;
        padding: 1.2rem 1.4rem;
        color: #FFFFFF;
        margin-top: 0.8rem;
        margin-bottom: 1rem;
    }
    .section-note {
        background: #F5F3FF;
        border: 1px solid #DDD6FE;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        color: #2E1065;
        font-size: 0.9rem;
        margin-bottom: 0.9rem;
    }
    div[data-baseweb="tab-list"] {
        gap: 0.45rem;
        background: #F1F5F9;
        padding: 0.35rem;
        border-radius: 12px;
        margin-bottom: 1rem;
    }
    button[data-baseweb="tab"] {
        border-radius: 9px !important;
        padding: 0.45rem 0.95rem !important;
        font-weight: 600 !important;
        color: #334155 !important;
    }
    button[data-baseweb="tab"][aria-selected="true"] {
        background: #5B21B6 !important;
        color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


def kpi_card(label: str, value: str, sub: str = "", border_color: str = CLR_PRIMARY):
    st.markdown(
        f"""
        <div class="kpi-card" style="border-left-color: {border_color};">
            <div class="kpi-label">{label}</div>
            <div class="kpi-value">{value}</div>
            <div class="kpi-sub">{sub}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


# ==========================================================
# KONSTANTA & PEMETAAN FITUR
# ==========================================================
DATA_FILENAME = "Kaggle_Credit_Card_Customer_Data.xlsx"
SHEET_NAME = "Data Pelanggan (Sample 500)"

FEATURE_COLS = [
    "Customer_Age",
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
    "Months_on_Book",
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Avg_Utilization_Ratio",
]
CAT_COLS = [
    "Gender",
    "Education_Level",
    "Marital_Status",
    "Income_Category",
    "Card_Category",
]
NUM_COLS = [c for c in FEATURE_COLS if c not in CAT_COLS]
CLUSTER_COLS = [
    "Credit_Limit",
    "Total_Revolving_Bal",
    "Total_Trans_Amt",
    "Total_Trans_Ct",
    "Avg_Utilization_Ratio",
]

INCOME_ORDER = [
    "Less than $40K",
    "$40K - $60K",
    "$60K - $80K",
    "$80K - $120K",
    "$120K+",
]
CARD_ORDER = ["Blue", "Silver", "Gold", "Platinum"]


# ==========================================================
# FUNGSI LOAD DATA, CLUSTERING & TRAINING MODEL
# ==========================================================
@st.cache_data
def load_data() -> pd.DataFrame:
    data_path = Path(__file__).resolve().parent / DATA_FILENAME
    df = pd.read_excel(data_path, sheet_name=SHEET_NAME, engine="openpyxl")
    df["Status"] = df["Attrition_Flag"].map(
        {"Existing Customer": "Aktif", "Attrited Customer": "Churn"}
    )
    df["Churn_Bin"] = (df["Attrition_Flag"] == "Attrited Customer").astype(int)
    return df


def load_or_stop() -> pd.DataFrame:
    try:
        return load_data()
    except FileNotFoundError:
        st.error(
            f"File `{DATA_FILENAME}` tidak ditemukan. Pastikan file Excel tersebut "
            "berada di folder yang sama dengan `app.py`."
        )
        st.stop()


@st.cache_resource
def train_classifiers(
    df: pd.DataFrame,
    test_size: float,
    use_balanced: bool,
    threshold: float,
    random_state: int = 42,
):
    X = df[FEATURE_COLS]
    y = df["Churn_Bin"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=y
    )

    prep_scaled = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", StandardScaler(), NUM_COLS),
        ]
    )
    prep_tree = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CAT_COLS),
            ("num", "passthrough", NUM_COLS),
        ]
    )

    cw = "balanced" if use_balanced else None

    model_defs = {
        "SVM (RBF)": Pipeline(
            [
                ("prep", prep_scaled),
                ("clf", SVC(probability=True, class_weight=cw, random_state=random_state)),
            ]
        ),
        "Logistic Regression": Pipeline(
            [
                ("prep", prep_scaled),
                ("clf", LogisticRegression(max_iter=1000, class_weight=cw, random_state=random_state)),
            ]
        ),
        "Decision Tree": Pipeline(
            [
                ("prep", prep_tree),
                ("clf", DecisionTreeClassifier(max_depth=5, class_weight=cw, random_state=random_state)),
            ]
        ),
        "Random Forest": Pipeline(
            [
                ("prep", prep_tree),
                ("clf", RandomForestClassifier(n_estimators=200, class_weight=cw, random_state=random_state)),
            ]
        ),
        "Gradient Boosting": Pipeline(
            [
                ("prep", prep_tree),
                ("clf", GradientBoostingClassifier(n_estimators=100, learning_rate=0.05, max_depth=3, random_state=random_state)),
            ]
        ),
    }

    fitted_models = {}
    probas = {}
    preds = {}
    rows = []

    for name, pipe in model_defs.items():
        pipe.fit(X_train, y_train)
        y_prob = pipe.predict_proba(X_test)[:, 1]
        y_pred = (y_prob >= threshold).astype(int)

        fitted_models[name] = pipe
        probas[name] = y_prob
        preds[name] = y_pred

        rows.append(
            {
                "Model": name,
                "Accuracy": round(float(accuracy_score(y_test, y_pred)), 4),
                "Precision": round(float(precision_score(y_test, y_pred, zero_division=0)), 4),
                "Recall": round(float(recall_score(y_test, y_pred, zero_division=0)), 4),
                "F1-Score": round(float(f1_score(y_test, y_pred, zero_division=0)), 4),
                "ROC-AUC": round(float(roc_auc_score(y_test, y_prob)), 4),
            }
        )

    metrics_df = (
        pd.DataFrame(rows)
        .sort_values(["ROC-AUC", "F1-Score"], ascending=False)
        .reset_index(drop=True)
    )
    return fitted_models, metrics_df, preds, probas, X_train, X_test, y_train, y_test


@st.cache_data
def run_kmeans(df: pd.DataFrame, k: int, random_state: int = 42):
    X_scaled = StandardScaler().fit_transform(df[CLUSTER_COLS])
    km = KMeans(n_clusters=k, n_init=10, random_state=random_state)
    labels = km.fit_predict(X_scaled)
    sil = float(silhouette_score(X_scaled, labels))
    df_out = df.copy()
    df_out["Klaster"] = labels

    summary = df_out.groupby("Klaster")[CLUSTER_COLS].mean().round(2)
    summary["Jumlah Nasabah"] = df_out["Klaster"].value_counts().sort_index()
    summary["Churn Rate (%)"] = (
        df_out.groupby("Klaster")["Churn_Bin"].mean() * 100
    ).round(2)
    return df_out, summary.reset_index(), sil


def clean_feature_label(raw: str) -> str:
    return (
        raw.replace("cat__", "")
        .replace("num__", "")
        .replace("_", " ")
    )


# ==========================================================
# LOAD DATA & HERO HEADER (LAYOUT TOP-TABS TANPA SIDEBAR)
# ==========================================================
df = load_or_stop()

st.markdown(
    """
    <div class="hero-box">
        <span class="hero-badge">UAS • ANALISIS & PREDIKSI CHURN NASABAH</span>
        <div class="hero-title">💳 Credit Card Customer Analytics</div>
        <p class="hero-sub">
            Eksplorasi data nasabah kartu kredit, segmentasi otomatis (K-Means Clustering),
            evaluasi 5 model klasifikasi churn, dan simulasi risiko nasabah keluar.
        </p>
    </div>
    """,
    unsafe_allow_html=True,
)

tab_overview, tab_eda, tab_cluster, tab_model, tab_predict = st.tabs(
    [
        "📊 Ringkasan",
        "🔍 Eksplorasi (EDA)",
        "🧩 Segmentasi Nasabah",
        "🤖 Evaluasi Model",
        "🎯 Prediksi Churn",
    ]
)

# ==========================================================
# TAB 1: RINGKASAN
# ==========================================================
with tab_overview:
    total_n = len(df)
    n_active = int((df["Churn_Bin"] == 0).sum())
    n_churn = int((df["Churn_Bin"] == 1).sum())
    retention_pct = n_active / total_n * 100
    churn_pct = n_churn / total_n * 100
    avg_limit = df["Credit_Limit"].mean()

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        kpi_card("Total Nasabah", f"{total_n}", f"{df.shape[1] - 2} kolom asli", CLR_PRIMARY)
    with k2:
        kpi_card("Tingkat Retensi", f"{retention_pct:.1f}%", f"{n_active} nasabah aktif", CLR_STAY)
    with k3:
        kpi_card("Tingkat Churn", f"{churn_pct:.1f}%", f"{n_churn} nasabah keluar", CLR_CHURN)
    with k4:
        kpi_card("Rata-rata Limit", f"${avg_limit:,.0f}", f"Median ${df['Credit_Limit'].median():,.0f}", CLR_AMBER)

    st.markdown("#### Pratinjau Sheet `Data Pelanggan (Sample 500)`")
    raw_cols = [
        "CLIENTNUM",
        "Attrition_Flag",
        "Customer_Age",
        "Gender",
        "Education_Level",
        "Marital_Status",
        "Income_Category",
        "Card_Category",
        "Months_on_Book",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Avg_Utilization_Ratio",
    ]
    st.dataframe(df[raw_cols].head(12), hide_index=True)

    c_left, c_right = st.columns([1.15, 1])
    with c_left:
        st.markdown("#### Ringkasan Berdasarkan Kategori Kartu")
        card_tbl = (
            df.groupby("Card_Category")
            .agg(
                Jumlah=("CLIENTNUM", "count"),
                Rata_Limit=("Credit_Limit", "mean"),
                Rata_Transaksi=("Total_Trans_Amt", "mean"),
                Avg_Util=("Avg_Utilization_Ratio", "mean"),
                Churn_Pct=("Churn_Bin", lambda s: s.mean() * 100),
            )
            .reindex([c for c in CARD_ORDER if c in df["Card_Category"].unique()])
            .reset_index()
        )
        card_tbl.columns = [
            "Kategori Kartu",
            "Jumlah",
            "Rata-rata Limit ($)",
            "Rata-rata Transaksi ($)",
            "Avg Utilization",
            "Churn Rate (%)",
        ]
        st.dataframe(
            card_tbl.round(
                {
                    "Rata-rata Limit ($)": 2,
                    "Rata-rata Transaksi ($)": 2,
                    "Avg Utilization": 3,
                    "Churn Rate (%)": 2,
                }
            ),
            hide_index=True,
        )

    with c_right:
        st.markdown("#### Pemeriksaan Kualitas Data")
        missing_n = int(df[raw_cols].isnull().sum().sum())
        dup_n = int(df[raw_cols].duplicated().sum())
        collinear_r = df["Credit_Limit"].corr(df["Avg_Open_To_Buy"])
        qc_tbl = pd.DataFrame(
            {
                "Pengecekan": [
                    "Missing values",
                    "Baris duplikat",
                    "Kolom ID (CLIENTNUM)",
                    "Korelasi Limit vs Open_To_Buy",
                    "Distribusi kelas target",
                ],
                "Hasil": [
                    f"{missing_n} sel kosong",
                    f"{dup_n} duplikat",
                    f"{df['CLIENTNUM'].nunique()} unik (dibuang saat modeling)",
                    f"r = {collinear_r:.3f} (Open_To_Buy dibuang)",
                    f"71,4% Aktif vs 28,6% Churn",
                ],
            }
        )
        st.dataframe(qc_tbl, hide_index=True)

    st.markdown("#### Statistik Deskriptif Fitur Numerik")
    num_all = [
        "Customer_Age",
        "Months_on_Book",
        "Credit_Limit",
        "Total_Revolving_Bal",
        "Avg_Open_To_Buy",
        "Total_Trans_Amt",
        "Total_Trans_Ct",
        "Avg_Utilization_Ratio",
    ]
    desc = df[num_all].describe().T[["count", "mean", "std", "min", "50%", "max"]].round(2)
    desc.columns = ["Count", "Mean", "Std", "Min", "Median", "Max"]
    st.dataframe(desc)

# ==========================================================
# TAB 2: EKSPLORASI DATA (EDA)
# ==========================================================
with tab_eda:
    st.markdown("#### Filter Data Eksplorasi")
    fl1, fl2, fl3 = st.columns(3)
    sel_cards = fl1.multiselect(
        "Kategori Kartu",
        options=[c for c in CARD_ORDER if c in df["Card_Category"].unique()],
        default=[c for c in CARD_ORDER if c in df["Card_Category"].unique()],
    )
    sel_income = fl2.multiselect(
        "Kategori Pendapatan",
        options=[i for i in INCOME_ORDER if i in df["Income_Category"].unique()],
        default=[i for i in INCOME_ORDER if i in df["Income_Category"].unique()],
    )
    sel_status = fl3.multiselect(
        "Status Nasabah",
        options=["Aktif", "Churn"],
        default=["Aktif", "Churn"],
    )

    fdf = df[
        df["Card_Category"].isin(sel_cards)
        & df["Income_Category"].isin(sel_income)
        & df["Status"].isin(sel_status)
    ].copy()

    if fdf.empty:
        st.warning("Tidak ada nasabah untuk kombinasi filter tersebut. Ubah pilihan filter di atas.")
    else:
        st.caption(f"Menampilkan **{len(fdf)}** dari {len(df)} nasabah.")

        # Baris 1: Donut Retensi vs Churn & Churn Rate per Kartu
        e1, e2 = st.columns(2)
        with e1:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            counts = fdf["Status"].value_counts().reindex(["Aktif", "Churn"], fill_value=0)
            vals = [counts["Aktif"], counts["Churn"]]
            wedges, texts, autotexts = ax.pie(
                vals,
                labels=["Aktif", "Churn"],
                colors=[CLR_STAY, CLR_CHURN],
                autopct=lambda p: f"{p:.1f}%" if p > 0 else "",
                startangle=90,
                pctdistance=0.76,
                wedgeprops={"width": 0.45, "edgecolor": "white", "linewidth": 2},
                textprops={"fontsize": 10, "fontweight": "bold"},
            )
            for t in autotexts:
                t.set_color("white")
            ax.text(0, 0, f"{len(fdf)}\nNasabah", ha="center", va="center", fontsize=12, fontweight="bold", color="#1E1B4B")
            ax.set_title("Proporsi Nasabah Aktif vs Churn", fontweight="bold", pad=10)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with e2:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            c_rate = (
                fdf.groupby("Card_Category")["Churn_Bin"].mean().mul(100)
                .reindex([c for c in CARD_ORDER if c in fdf["Card_Category"].unique()])
            )
            bar_clrs = [CLR_INDIGO, "#6D28D9", CLR_AMBER, CLR_CHURN][: len(c_rate)]
            bars = ax.bar(c_rate.index, c_rate.values, color=bar_clrs, edgecolor="white")
            for b in bars:
                ax.text(
                    b.get_x() + b.get_width() / 2,
                    b.get_height() + 1.0,
                    f"{b.get_height():.1f}%",
                    ha="center",
                    va="bottom",
                    fontsize=9,
                    fontweight="bold",
                )
            ax.set_title("Tingkat Churn (%) per Kategori Kartu", fontweight="bold", pad=10)
            ax.set_ylabel("Churn Rate (%)")
            ax.set_ylim(0, max(c_rate.max(), 10) * 1.25)
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Baris 2: Distribusi Frekuensi Transaksi & Scatter Limit vs Transaksi
        e3, e4 = st.columns(2)
        with e3:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            for st_lbl, clr in [("Aktif", CLR_STAY), ("Churn", CLR_CHURN)]:
                sub = fdf[fdf["Status"] == st_lbl]
                if not sub.empty:
                    sns.histplot(
                        sub["Total_Trans_Ct"],
                        bins=18,
                        kde=len(sub) > 2,
                        color=clr,
                        alpha=0.45,
                        label=st_lbl,
                        ax=ax,
                    )
            ax.set_title("Distribusi Frekuensi Transaksi (Total_Trans_Ct)", fontweight="bold", pad=10)
            ax.set_xlabel("Jumlah Transaksi")
            ax.set_ylabel("Jumlah Nasabah")
            ax.legend()
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with e4:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            for st_lbl, clr in [("Aktif", CLR_STAY), ("Churn", CLR_CHURN)]:
                sub = fdf[fdf["Status"] == st_lbl]
                if not sub.empty:
                    ax.scatter(
                        sub["Total_Trans_Ct"],
                        sub["Total_Trans_Amt"],
                        color=clr,
                        alpha=0.68,
                        s=34,
                        edgecolors="white",
                        linewidths=0.4,
                        label=st_lbl,
                    )
            ax.set_title("Frekuensi vs Nilai Transaksi per Status", fontweight="bold", pad=10)
            ax.set_xlabel("Frekuensi Transaksi (kali)")
            ax.set_ylabel("Total Nilai Transaksi ($)")
            ax.legend()
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Baris 3: Churn Rate per Pendidikan & Status Pernikahan
        e5, e6 = st.columns(2)
        with e5:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            edu = fdf.groupby("Education_Level")["Churn_Bin"].mean().mul(100).sort_values()
            bars = ax.barh(edu.index, edu.values, color="#6D28D9")
            for b in bars:
                ax.text(
                    b.get_width() + 0.8,
                    b.get_y() + b.get_height() / 2,
                    f"{b.get_width():.1f}%",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax.set_title("Churn Rate (%) per Tingkat Pendidikan", fontweight="bold", pad=10)
            ax.set_xlabel("Churn Rate (%)")
            ax.set_xlim(0, max(edu.max(), 10) * 1.22)
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with e6:
            fig, ax = plt.subplots(figsize=(6.0, 4.0))
            mar = fdf.groupby("Marital_Status")["Churn_Bin"].mean().mul(100).sort_values()
            bars = ax.barh(mar.index, mar.values, color=CLR_INDIGO)
            for b in bars:
                ax.text(
                    b.get_width() + 0.8,
                    b.get_y() + b.get_height() / 2,
                    f"{b.get_width():.1f}%",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax.set_title("Churn Rate (%) per Status Pernikahan", fontweight="bold", pad=10)
            ax.set_xlabel("Churn Rate (%)")
            ax.set_xlim(0, max(mar.max(), 10) * 1.22)
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        # Baris 4: Heatmap Korelasi & Boxplot Utilization
        e7, e8 = st.columns(2)
        with e7:
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            corr_cols = [
                "Churn_Bin",
                "Total_Trans_Ct",
                "Total_Trans_Amt",
                "Avg_Utilization_Ratio",
                "Total_Revolving_Bal",
                "Credit_Limit",
                "Avg_Open_To_Buy",
                "Customer_Age",
            ]
            corr_mat = fdf[corr_cols].corr()
            sns.heatmap(
                corr_mat,
                annot=True,
                fmt=".2f",
                cmap="PuOr_r",
                center=0,
                vmin=-1,
                vmax=1,
                ax=ax,
                annot_kws={"size": 7.5},
            )
            ax.set_title("Heatmap Korelasi Fitur Numerik", fontweight="bold", pad=10)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

        with e8:
            fig, ax = plt.subplots(figsize=(6.4, 4.8))
            order_st = [s for s in ["Aktif", "Churn"] if s in fdf["Status"].unique()]
            pal_st = {s: (CLR_STAY if s == "Aktif" else CLR_CHURN) for s in order_st}
            sns.boxplot(
                x="Status",
                y="Avg_Utilization_Ratio",
                hue="Status",
                dodge=False,
                data=fdf,
                order=order_st,
                hue_order=order_st,
                palette=pal_st,
                ax=ax,
            )
            if ax.get_legend() is not None:
                ax.get_legend().remove()
            ax.set_title("Rasio Pemakaian Limit (Utilization) vs Status", fontweight="bold", pad=10)
            ax.set_xlabel("Status Nasabah")
            ax.set_ylabel("Avg Utilization Ratio")
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)

# ==========================================================
# TAB 3: SEGMENTASI NASABAH (K-MEANS CLUSTERING)
# ==========================================================
with tab_cluster:
    st.markdown(
        '<div class="section-note">'
        "Segmentasi otomatis mengelompokkan nasabah berdasarkan 5 metrik finansial utama "
        "(<code>Credit_Limit</code>, <code>Total_Revolving_Bal</code>, <code>Total_Trans_Amt</code>, "
        "<code>Total_Trans_Ct</code>, dan <code>Avg_Utilization_Ratio</code>) yang sudah distandardisasi "
        "dengan <code>StandardScaler</code>."
        "</div>",
        unsafe_allow_html=True,
    )

    k_col, info_col = st.columns([1, 2])
    with k_col:
        n_clusters = st.slider("Jumlah Klaster (K)", min_value=2, max_value=5, value=3, step=1)

    df_cl, cl_summary, sil_score = run_kmeans(df, k=n_clusters)
    highest_churn_cl = int(cl_summary.sort_values("Churn Rate (%)", ascending=False).iloc[0]["Klaster"])
    lowest_churn_cl = int(cl_summary.sort_values("Churn Rate (%)", ascending=True).iloc[0]["Klaster"])

    with info_col:
        ck1, ck2, ck3 = st.columns(3)
        with ck1:
            kpi_card("Silhouette Score", f"{sil_score:.4f}", f"Untuk K = {n_clusters} klaster", CLR_INDIGO)
        with ck2:
            kpi_card(
                "Risiko Tertinggi",
                f"Klaster {highest_churn_cl}",
                f"Churn {cl_summary.loc[cl_summary['Klaster']==highest_churn_cl, 'Churn Rate (%)'].values[0]:.1f}%",
                CLR_CHURN,
            )
        with ck3:
            kpi_card(
                "Paling Loyal",
                f"Klaster {lowest_churn_cl}",
                f"Churn {cl_summary.loc[cl_summary['Klaster']==lowest_churn_cl, 'Churn Rate (%)'].values[0]:.1f}%",
                CLR_STAY,
            )

    cl1, cl2 = st.columns(2)
    with cl1:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        for cid in sorted(df_cl["Klaster"].unique()):
            sub = df_cl[df_cl["Klaster"] == cid]
            ax.scatter(
                sub["Total_Trans_Ct"],
                sub["Total_Trans_Amt"],
                color=CLUSTER_PALETTE[cid % len(CLUSTER_PALETTE)],
                label=f"Klaster {cid} (n={len(sub)})",
                alpha=0.72,
                s=38,
                edgecolors="white",
                linewidths=0.4,
            )
        ax.set_title("Peta Segmen: Frekuensi vs Nilai Transaksi", fontweight="bold", pad=10)
        ax.set_xlabel("Total_Trans_Ct")
        ax.set_ylabel("Total_Trans_Amt ($)")
        ax.legend()
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with cl2:
        fig, ax = plt.subplots(figsize=(6.2, 4.2))
        x_lbls = [f"Klaster {int(c)}" for c in cl_summary["Klaster"]]
        clrs = [CLUSTER_PALETTE[int(c) % len(CLUSTER_PALETTE)] for c in cl_summary["Klaster"]]
        bars = ax.bar(x_lbls, cl_summary["Churn Rate (%)"], color=clrs)
        for b in bars:
            ax.text(
                b.get_x() + b.get_width() / 2,
                b.get_height() + 0.8,
                f"{b.get_height():.1f}%",
                ha="center",
                va="bottom",
                fontsize=9,
                fontweight="bold",
            )
        ax.set_title("Tingkat Churn (%) di Setiap Klaster", fontweight="bold", pad=10)
        ax.set_ylabel("Churn Rate (%)")
        ax.set_ylim(0, cl_summary["Churn Rate (%)"].max() * 1.25)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Profil Rata-rata Tiap Klaster")
    st.dataframe(cl_summary, hide_index=True)

# ==========================================================
# TAB 4: EVALUASI MODEL KLASIFIKASI
# ==========================================================
with tab_model:
    st.markdown("#### Pengaturan Pelatihan Model")
    mc1, mc2, mc3 = st.columns([1, 1, 1])
    test_size_pct = mc1.slider("Proporsi Data Uji (%)", 15, 30, 20, step=5)
    threshold = mc2.slider("Threshold Probabilitas Churn", 0.15, 0.70, 0.30, step=0.05)
    use_balanced = mc3.checkbox(
        "Aktifkan class_weight='balanced'",
        value=True,
        help="Membantu model menangkap lebih banyak kasus Churn karena kelas Churn hanya 28,6%.",
    )

    fitted_models, metrics_df, preds, probas, X_train, X_test, y_train, y_test = train_classifiers(
        df,
        test_size=test_size_pct / 100.0,
        use_balanced=use_balanced,
        threshold=threshold,
    )
    best_clf_name = metrics_df.loc[0, "Model"]

    st.markdown(
        f'<div class="section-note">'
        f"Data dibagi stratified: <b>{len(X_train)} data latih</b> & <b>{len(X_test)} data uji</b> "
        f"({int(y_test.sum())} kasus Churn pada data uji). Kolom <code>CLIENTNUM</code> dan "
        f"<code>Avg_Open_To_Buy</code> (kolinear r = 0,995 dengan limit kredit) dibuang. "
        f"Model dengan ROC-AUC tertinggi saat ini: <b>{best_clf_name}</b> "
        f"(ROC-AUC = <b>{metrics_df.loc[0, 'ROC-AUC']:.4f}</b>, F1 = <b>{metrics_df.loc[0, 'F1-Score']:.4f}</b>)."
        "</div>",
        unsafe_allow_html=True,
    )

    st.markdown("#### Tabel Perbandingan 5 Model Klasifikasi")
    st.dataframe(metrics_df, hide_index=True)

    if not use_balanced:
        st.caption(
            "Catatan: tanpa `class_weight='balanced'`, model cenderung menebak kelas mayoritas (Aktif) "
            "sehingga Recall & F1-Score churn bisa turun drastis atau bahkan 0."
        )

    # Chart perbandingan ROC-AUC & F1-Score
    p1, p2 = st.columns(2)
    with p1:
        fig, ax = plt.subplots(figsize=(6.2, 3.9))
        pdf = metrics_df.sort_values("ROC-AUC", ascending=True)
        bars = ax.barh(pdf["Model"], pdf["ROC-AUC"], color=CLR_PRIMARY)
        for b in bars:
            ax.text(
                b.get_width() + 0.01,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.4f}",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xlim(0, 1.0)
        ax.set_title("Perbandingan ROC-AUC", fontweight="bold", pad=10)
        ax.set_xlabel("ROC-AUC Score")
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with p2:
        fig, ax = plt.subplots(figsize=(6.2, 3.9))
        pdf = metrics_df.sort_values("F1-Score", ascending=True)
        bars = ax.barh(pdf["Model"], pdf["F1-Score"], color=CLR_CHURN)
        for b in bars:
            ax.text(
                b.get_width() + 0.01,
                b.get_y() + b.get_height() / 2,
                f"{b.get_width():.4f}",
                va="center",
                fontsize=8.5,
                fontweight="bold",
            )
        ax.set_xlim(0, max(pdf["F1-Score"].max(), 0.2) * 1.25)
        ax.set_title("Perbandingan F1-Score (Kelas Churn)", fontweight="bold", pad=10)
        ax.set_xlabel("F1-Score")
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    st.markdown("#### Diagnostik Detail Model")
    sel_diag = st.selectbox(
        "Pilih model yang ingin diperiksa:",
        options=metrics_df["Model"].tolist(),
        index=0,
    )

    d1, d2 = st.columns(2)
    with d1:
        cm = confusion_matrix(y_test, preds[sel_diag])
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Purples",
            xticklabels=["Pred Aktif", "Pred Churn"],
            yticklabels=["Aktual Aktif", "Aktual Churn"],
            cbar=False,
            annot_kws={"size": 13, "fontweight": "bold"},
            ax=ax,
        )
        ax.set_title(f"Confusion Matrix — {sel_diag}", fontweight="bold", pad=10)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with d2:
        fig, ax = plt.subplots(figsize=(5.8, 4.0))
        for m_name in metrics_df["Model"].tolist():
            fpr, tpr, _ = roc_curve(y_test, probas[m_name])
            auc_v = roc_auc_score(y_test, probas[m_name])
            lw = 2.6 if m_name == sel_diag else 1.2
            alpha = 1.0 if m_name == sel_diag else 0.45
            ax.plot(fpr, tpr, linewidth=lw, alpha=alpha, label=f"{m_name} ({auc_v:.3f})")
        ax.plot([0, 1], [0, 1], linestyle="--", color="#94A3B8", linewidth=1.2, label="Acak (0.500)")
        ax.set_title("Kurva ROC Semua Model", fontweight="bold", pad=10)
        ax.set_xlabel("False Positive Rate")
        ax.set_ylabel("True Positive Rate (Recall)")
        ax.legend(fontsize=7.8, loc="lower right")
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    # Top fitur untuk model tree atau Logistic Regression
    sel_pipe = fitted_models[sel_diag]
    sel_est = sel_pipe.named_steps["clf"]
    if hasattr(sel_est, "feature_importances_"):
        st.markdown(f"#### Top 10 Fitur Berpengaruh ({sel_diag})")
        fn = sel_pipe.named_steps["prep"].get_feature_names_out()
        fi_df = (
            pd.DataFrame(
                {"Fitur": [clean_feature_label(x) for x in fn], "Importance": sel_est.feature_importances_}
            )
            .sort_values("Importance", ascending=False)
            .head(10)
            .sort_values("Importance", ascending=True)
        )
        fig, ax = plt.subplots(figsize=(8.0, 3.8))
        ax.barh(fi_df["Fitur"], fi_df["Importance"], color=CLR_INDIGO)
        ax.set_title(f"Feature Importance — {sel_diag}", fontweight="bold", pad=8)
        sns.despine(ax=ax)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
    elif hasattr(sel_est, "coef_"):
        st.markdown(f"#### Top 10 Koefisien Terbesar ({sel_diag})")
        fn = sel_pipe.named_steps["prep"].get_feature_names_out()
        coef_df = (
            pd.DataFrame(
                {
                    "Fitur": [clean_feature_label(x) for x in fn],
                    "Koefisien": sel_est.coef_[0],
                    "Abs": np.abs(sel_est.coef_[0]),
                }
            )
            .sort_values("Abs", ascending=False)
            .head(10)
        )
        st.dataframe(coef_df[["Fitur", "Koefisien"]].round(3), hide_index=True)

# ==========================================================
# TAB 5: PREDIKSI CHURN INTERAKTIF
# ==========================================================
with tab_predict:
    st.markdown("#### Simulasi Prediksi Risiko Nasabah Churn")
    st.caption(
        f"Form ini memakai model dan pengaturan aktif dari tab Evaluasi Model "
        f"(model terbaik: **{best_clf_name}**, threshold aktif: **{threshold:.2f}**)."
    )

    with st.form("churn_form"):
        f_left, f_right = st.columns(2)
        with f_left:
            st.markdown("**Profil Nasabah**")
            in_age = st.slider("Usia Nasabah (tahun)", 21, 70, 45)
            in_gender = st.selectbox("Jenis Kelamin", ["Male", "Female"])
            in_edu = st.selectbox(
                "Pendidikan Terakhir",
                sorted(df["Education_Level"].unique().tolist()),
                index=sorted(df["Education_Level"].unique().tolist()).index("Graduate"),
            )
            in_marital = st.selectbox(
                "Status Pernikahan",
                sorted(df["Marital_Status"].unique().tolist()),
            )
            in_income = st.selectbox(
                "Kategori Pendapatan",
                INCOME_ORDER,
                index=1,
            )
            in_card = st.selectbox("Kategori Kartu", CARD_ORDER, index=0)

        with f_right:
            st.markdown("**Aktivitas & Finansial Kartu**")
            in_mob = st.slider("Lama Menjadi Nasabah (bulan)", 12, 60, 34)
            in_limit = st.number_input("Limit Kredit ($)", min_value=1000.0, max_value=50000.0, value=7000.0, step=250.0)
            in_revolving = st.number_input("Saldo Revolving ($)", min_value=0.0, max_value=5000.0, value=950.0, step=50.0)
            in_trans_amt = st.number_input("Total Nilai Transaksi ($)", min_value=300.0, max_value=25000.0, value=4500.0, step=100.0)
            in_trans_ct = st.slider("Frekuensi Transaksi (kali)", 10, 140, 55)
            in_model_choice = st.selectbox("Model Utama", metrics_df["Model"].tolist(), index=0)

        go_predict = st.form_submit_button("Cek Risiko Churn", type="primary")

    if go_predict:
        calc_util = min(max(in_revolving / in_limit, 0.0), 1.0)
        calc_otb = max(in_limit - in_revolving, 0.0)

        sample = pd.DataFrame(
            [
                {
                    "Customer_Age": in_age,
                    "Gender": in_gender,
                    "Education_Level": in_edu,
                    "Marital_Status": in_marital,
                    "Income_Category": in_income,
                    "Card_Category": in_card,
                    "Months_on_Book": in_mob,
                    "Credit_Limit": in_limit,
                    "Total_Revolving_Bal": in_revolving,
                    "Total_Trans_Amt": in_trans_amt,
                    "Total_Trans_Ct": in_trans_ct,
                    "Avg_Utilization_Ratio": calc_util,
                }
            ]
        )

        comp_rows = []
        for m_name, m_pipe in fitted_models.items():
            p_val = float(m_pipe.predict_proba(sample)[0, 1])
            comp_rows.append(
                {
                    "Model": m_name,
                    "Probabilitas Churn (%)": round(p_val * 100, 1),
                    "Prediksi": "Churn" if p_val >= threshold else "Aktif",
                }
            )
        comp_df = pd.DataFrame(comp_rows)

        main_prob = float(
            comp_df.loc[comp_df["Model"] == in_model_choice, "Probabilitas Churn (%)"].values[0]
        )
        is_churn = main_prob >= (threshold * 100)

        bg = (
            "linear-gradient(120deg, #9F1239 0%, #E11D48 100%)"
            if is_churn
            else "linear-gradient(120deg, #065F46 0%, #059669 100%)"
        )
        verdict = "BERISIKO CHURN (PERLU RETENSI)" if is_churn else "DIPREDIKSI TETAP AKTIF"
        advice = (
            "Pertimbangkan promo cashback, peningkatan engagement transaksi, atau penawaran bebas iuran tahunan."
            if is_churn
            else "Pertahankan kualitas layanan dan tawarkan program loyalitas atau upgrade tier kartu jika memenuhi syarat."
        )

        st.markdown(
            f"""
            <div class="result-banner" style="background: {bg};">
                <div style="font-size:0.85rem; opacity:0.9; font-weight:600;">HASIL PREDIKSI — {in_model_choice}</div>
                <div style="font-size:1.6rem; font-weight:800; margin:0.2rem 0;">{verdict}</div>
                <div style="font-size:1rem;">Probabilitas Churn: <b>{main_prob:.1f}%</b> &nbsp;|&nbsp; Avg Utilization otomatis: <b>{calc_util:.2%}</b> &nbsp;|&nbsp; Open To Buy: <b>${calc_otb:,.0f}</b></div>
                <div style="font-size:0.88rem; margin-top:0.4rem; opacity:0.95;">Saran aksi: {advice}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        r_left, r_right = st.columns([1, 1.3])
        with r_left:
            st.markdown("#### Perbandingan 5 Model")
            st.dataframe(comp_df, hide_index=True)
        with r_right:
            fig, ax = plt.subplots(figsize=(6.0, 3.3))
            bar_colors = [
                CLR_CHURN if row["Prediksi"] == "Churn" else CLR_STAY
                for _, row in comp_df.iterrows()
            ]
            bars = ax.barh(comp_df["Model"], comp_df["Probabilitas Churn (%)"], color=bar_colors)
            ax.axvline(threshold * 100, color="#1E1B4B", linestyle="--", linewidth=1.4, label=f"Threshold {threshold*100:.0f}%")
            for b in bars:
                ax.text(
                    b.get_width() + 1.2,
                    b.get_y() + b.get_height() / 2,
                    f"{b.get_width():.1f}%",
                    va="center",
                    fontsize=8.5,
                    fontweight="bold",
                )
            ax.set_xlim(0, 105)
            ax.set_xlabel("Probabilitas Churn (%)")
            ax.set_title("Perbandingan Probabilitas Antar Model", fontweight="bold", pad=8)
            ax.legend(fontsize=8)
            sns.despine(ax=ax)
            fig.tight_layout()
            st.pyplot(fig)
            plt.close(fig)
