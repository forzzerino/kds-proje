from __future__ import annotations

import base64
from pathlib import Path

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


APP_TITLE = "Tedarikçi Seçim & Portföy Analizi KDS"
DATA_PATH = Path(__file__).with_name("sample_data.csv")
REPORT_PDF_PATH = Path(__file__).parent / "docs" / "tedarikci-secimi-kds-proje-raporu.pdf"

REQUIRED_COLUMNS = [
    "Product type",
    "Supplier name",
    "Lead time",
    "Manufacturing costs",
    "Shipping costs",
    "Production volumes",
    "Defect rates",
    "Inspection results",
    "Shipping carriers",
    "Location",
]

NUMERIC_COLUMNS = [
    "Lead time",
    "Manufacturing costs",
    "Shipping costs",
    "Production volumes",
    "Defect rates",
]

# Turkish translations for the UI
COL_MAP = {
    "Defect rates": "Kusur Oranı (%)",
    "Lead time": "Teslimat Süresi (Gün)",
    "Total Cost": "Toplam Maliyet ($)",
    "Manufacturing costs": "Üretim Maliyeti ($)",
    "Shipping costs": "Nakliye Maliyeti ($)",
    "Production volumes": "Üretim Hacmi (Adet)",
    "Inspection Score": "Denetim Skoru",
    "Supplier name": "Tedarikçi",
    "Product type": "Ürün Grubu",
}

SCENARIOS = {
    "Dengeli Senaryo": {
        "Maliyet": 30,
        "Kalite / Kusur Oranı": 30,
        "Teslimat Hızı": 25,
        "Üretim Hacmi": 10,
        "Denetim Sonucu": 5,
    },
    "Maliyet Odaklı Senaryo": {
        "Maliyet": 50,
        "Kalite / Kusur Oranı": 20,
        "Teslimat Hızı": 20,
        "Üretim Hacmi": 5,
        "Denetim Sonucu": 5,
    },
    "Kalite Odaklı Senaryo": {
        "Maliyet": 20,
        "Kalite / Kusur Oranı": 50,
        "Teslimat Hızı": 15,
        "Üretim Hacmi": 5,
        "Denetim Sonucu": 10,
    },
    "Hız Odaklı Senaryo": {
        "Maliyet": 20,
        "Kalite / Kusur Oranı": 20,
        "Teslimat Hızı": 50,
        "Üretim Hacmi": 5,
        "Denetim Sonucu": 5,
    },
    "Kapasite Odaklı Senaryo": {
        "Maliyet": 20,
        "Kalite / Kusur Oranı": 20,
        "Teslimat Hızı": 20,
        "Üretim Hacmi": 35,
        "Denetim Sonucu": 5,
    },
}

# --- STYLING & THEME HELPERS ---
COLOR_PALETTE = ["#3b82f6", "#10b981", "#8b5cf6", "#f59e0b", "#ef4444", "#06b6d4"]

def apply_chart_theme(fig: go.Figure) -> go.Figure:
    fig.update_layout(
        plot_bgcolor="rgba(0,0,0,0)",
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(family="Inter, sans-serif", size=15),
        margin=dict(l=10, r=10, t=60, b=20),
        title_font=dict(size=22, family="Inter, sans-serif"),
        hoverlabel=dict(bgcolor="rgba(255,255,255,0.9)", font_size=14, font_family="Inter, sans-serif", font_color="#000"),
        colorway=COLOR_PALETTE,
        dragmode=False,
        polar=dict(
            bgcolor="rgba(0,0,0,0)",
            radialaxis=dict(visible=True, gridcolor="rgba(128,128,128,0.2)", linecolor="rgba(128,128,128,0.2)")
        )
    )
    try:
        fig.update_xaxes(showgrid=False, zeroline=False, fixedrange=True, title_font=dict(size=17, weight="bold"), tickfont=dict(size=15))
        fig.update_yaxes(gridcolor="rgba(128, 128, 128, 0.1)", zeroline=False, fixedrange=True, title_font=dict(size=17, weight="bold"), tickfont=dict(size=15))
    except Exception:
        pass
    return fig

def style_dataframe(df: pd.DataFrame, subset: list[str], cmap: str = "Blues"):
    if df.empty:
        return df
    # Use only columns that actually exist in the dataframe
    valid_subset = [c for c in subset if c in df.columns]
    if not valid_subset:
        return df
    return df.style.background_gradient(cmap=cmap, subset=valid_subset).format(precision=2)


# --- DATA PROCESSING ---
def normalize_column_name(column: str) -> str:
    key = (
        str(column)
        .strip()
        .lower()
        .replace("_", " ")
        .replace("-", " ")
        .replace("/", " ")
    )
    key = " ".join(key.split())
    aliases = {
        "product type": "Product type",
        "product": "Product type",
        "supplier name": "Supplier name",
        "supplier": "Supplier name",
        "lead time": "Lead time",
        "manufacturing costs": "Manufacturing costs",
        "manufacturing cost": "Manufacturing costs",
        "shipping costs": "Shipping costs",
        "shipping cost": "Shipping costs",
        "production volumes": "Production volumes",
        "production volume": "Production volumes",
        "defect rates": "Defect rates",
        "defect rate": "Defect rates",
        "inspection results": "Inspection results",
        "inspection result": "Inspection results",
        "shipping carriers": "Shipping carriers",
        "shipping carrier": "Shipping carriers",
        "location": "Location",
    }
    return aliases.get(key, str(column).strip())


def minmax_score(series: pd.Series, higher_is_better: bool = True) -> pd.Series:
    values = pd.to_numeric(series, errors="coerce")
    minimum = values.min()
    maximum = values.max()
    if pd.isna(minimum) or pd.isna(maximum) or minimum == maximum:
        return pd.Series(np.full(len(values), 100.0), index=series.index)
    score = (values - minimum) / (maximum - minimum) * 100
    if not higher_is_better:
        score = 100 - score
    return score.clip(0, 100).round(2)


def inspection_to_score(series: pd.Series) -> pd.Series:
    mapping = {"pass": 100, "pending": 50, "fail": 0}
    normalized = series.astype(str).str.strip().str.lower()
    scores = normalized.map(mapping)
    if scores.isna().any():
        fallback = pd.factorize(normalized.fillna("unknown"))[0].astype(float)
        fallback = pd.Series(fallback, index=series.index)
        scores = scores.fillna(minmax_score(fallback, True))
    return scores.astype(float).clip(0, 100)


def clean_data(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    cleaned = df.copy()
    cleaned.columns = [normalize_column_name(col) for col in cleaned.columns]
    warnings: list[str] = []

    missing_columns = [col for col in REQUIRED_COLUMNS if col not in cleaned.columns]
    for col in missing_columns:
        if col in NUMERIC_COLUMNS:
            cleaned[col] = np.nan
        else:
            cleaned[col] = "Unknown"
    if missing_columns:
        warnings.append("Eksik kolonlar varsayılan değerlerle eklendi: " + ", ".join(missing_columns))

    for col in NUMERIC_COLUMNS:
        cleaned[col] = pd.to_numeric(cleaned[col], errors="coerce")
        if cleaned[col].isna().all():
            cleaned[col] = 0
        else:
            cleaned[col] = cleaned[col].fillna(cleaned[col].mean())

    for col in ["Product type", "Supplier name", "Inspection results", "Shipping carriers", "Location"]:
        cleaned[col] = cleaned[col].fillna("Unknown").astype(str).str.strip().replace("", "Unknown")

    cleaned["Total Cost"] = cleaned["Manufacturing costs"] + cleaned["Shipping costs"]
    cleaned["Inspection Score"] = inspection_to_score(cleaned["Inspection results"])
    
    # Translate columns
    cleaned.rename(columns=COL_MAP, inplace=True)
    return cleaned, warnings


@st.cache_data(show_spinner=False)
def read_csv_bytes(data: bytes) -> pd.DataFrame:
    from io import BytesIO
    return pd.read_csv(BytesIO(data))


def load_data() -> tuple[pd.DataFrame, list[str]]:
    warnings: list[str] = []
    try:
        if "uploaded_file_bytes" in st.session_state and st.session_state["uploaded_file_bytes"] is not None:
            raw_df = read_csv_bytes(st.session_state["uploaded_file_bytes"])
        elif DATA_PATH.exists():
            raw_df = pd.read_csv(DATA_PATH)
        else:
            raw_df = build_internal_sample()
    except Exception as exc:
        raw_df = build_internal_sample()
        warnings.append(f"CSV okunamadı, örnek veri kullanıldı. Hata: {exc}")

    cleaned, clean_warnings = clean_data(raw_df)
    warnings.extend(clean_warnings)
    return cleaned, warnings


def build_internal_sample() -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Product type": ["skincare", "haircare", "cosmetics", "skincare", "haircare", "cosmetics", "skincare"],
            "Supplier name": ["Supplier 1", "Supplier 2", "Supplier 3", "Supplier 4", "Supplier 5", "Supplier 1", "Supplier 2"],
            "Lead time": [12, 18, 9, 24, 15, 10, 16],
            "Manufacturing costs": [35, 42, 31, 50, 38, 29, 45],
            "Shipping costs": [6, 5, 8, 4, 7, 6, 5],
            "Production volumes": [600, 750, 500, 900, 680, 550, 800],
            "Defect rates": [1.2, 2.8, 0.9, 3.5, 1.7, 1.0, 2.5],
            "Inspection results": ["Pass", "Pending", "Pass", "Fail", "Pass", "Pass", "Pending"],
            "Shipping carriers": ["Carrier A", "Carrier B", "Carrier A", "Carrier C", "Carrier B", "Carrier A", "Carrier B"],
            "Location": ["Delhi", "Mumbai", "Kolkata", "Bangalore", "Chennai", "Delhi", "Mumbai"],
        }
    )


def supplier_product_summary(df: pd.DataFrame) -> pd.DataFrame:
    grouped = (
        df.groupby([COL_MAP["Product type"], COL_MAP["Supplier name"]], as_index=False)
        .agg({
            COL_MAP["Lead time"]: "mean",
            COL_MAP["Manufacturing costs"]: "mean",
            COL_MAP["Shipping costs"]: "mean",
            COL_MAP["Total Cost"]: "mean",
            COL_MAP["Production volumes"]: "mean",
            COL_MAP["Defect rates"]: "mean",
            COL_MAP["Inspection Score"]: "mean",
        })
    )
    # Add record counts
    counts = df.groupby([COL_MAP["Product type"], COL_MAP["Supplier name"]]).size().reset_index(name="Kayıt Sayısı")
    grouped = grouped.merge(counts, on=[COL_MAP["Product type"], COL_MAP["Supplier name"]])
    return grouped


def add_decision_scores(df: pd.DataFrame, weights: dict[str, int]) -> pd.DataFrame:
    scored = df.copy()
    scored["Maliyet Skoru"] = minmax_score(scored[COL_MAP["Total Cost"]], higher_is_better=False)
    scored["Kalite Skoru"] = minmax_score(scored[COL_MAP["Defect rates"]], higher_is_better=False)
    scored["Hız Skoru"] = minmax_score(scored[COL_MAP["Lead time"]], higher_is_better=False)
    scored["Kapasite Skoru"] = minmax_score(scored[COL_MAP["Production volumes"]], higher_is_better=True)
    scored[COL_MAP["Inspection Score"]] = scored[COL_MAP["Inspection Score"]].astype(float)
    
    scored["Karar Skoru"] = (
        scored["Maliyet Skoru"] * weights["Maliyet"] / 100
        + scored["Kalite Skoru"] * weights["Kalite / Kusur Oranı"] / 100
        + scored["Hız Skoru"] * weights["Teslimat Hızı"] / 100
        + scored["Kapasite Skoru"] * weights["Üretim Hacmi"] / 100
        + scored[COL_MAP["Inspection Score"]] * weights["Denetim Sonucu"] / 100
    ).round(2)
    return scored.sort_values("Karar Skoru", ascending=False).reset_index(drop=True)


def portfolio_summary(df: pd.DataFrame) -> pd.DataFrame:
    summary = (
        df.groupby(COL_MAP["Supplier name"], as_index=False)
        .agg(
            Avg_Defect_Rate=(COL_MAP["Defect rates"], "mean"),
            Avg_Lead_Time=(COL_MAP["Lead time"], "mean"),
            Avg_Total_Cost=(COL_MAP["Total Cost"], "mean"),
            Avg_Production_Volume=(COL_MAP["Production volumes"], "mean"),
            Pass_Rate=("Inspection results", lambda s: (s.astype(str).str.lower() == "pass").mean() * 100),
            Product_Group_Count=(COL_MAP["Product type"], "nunique"),
            Record_Count=(COL_MAP["Supplier name"], "size"),
        )
        .rename(
            columns={
                "Avg_Defect_Rate": f"Ortalama {COL_MAP['Defect rates']}",
                "Avg_Lead_Time": f"Ortalama {COL_MAP['Lead time']}",
                "Avg_Total_Cost": f"Ortalama {COL_MAP['Total Cost']}",
                "Avg_Production_Volume": f"Ortalama {COL_MAP['Production volumes']}",
                "Pass_Rate": "Denetim Geçme Oranı (%)",
                "Product_Group_Count": "Ürün Grubu Sayısı",
                "Record_Count": "Kayıt Sayısı",
            }
        )
    )
    summary["Maliyet Skoru"] = minmax_score(summary[f"Ortalama {COL_MAP['Total Cost']}"], False)
    summary["Kalite Skoru"] = minmax_score(summary[f"Ortalama {COL_MAP['Defect rates']}"], False)
    summary["Hız Skoru"] = minmax_score(summary[f"Ortalama {COL_MAP['Lead time']}"], False)
    summary["Kapasite Skoru"] = minmax_score(summary[f"Ortalama {COL_MAP['Production volumes']}"], True)
    summary["Denetim Skoru"] = summary["Denetim Geçme Oranı (%)"]
    
    summary["Portföy Skoru"] = (
        summary["Maliyet Skoru"] * 0.25
        + summary["Kalite Skoru"] * 0.30
        + summary["Hız Skoru"] * 0.20
        + summary["Kapasite Skoru"] * 0.15
        + summary["Denetim Skoru"] * 0.10
    ).round(2)
    return summary.sort_values("Portföy Skoru", ascending=False).reset_index(drop=True)


def decision_comment(weights: dict[str, int], best_supplier: str) -> str:
    dominant = max(weights, key=weights.get)
    explanations = {
        "Maliyet": "toplam maliyeti düşük tedarikçiler öne çıkmıştır",
        "Kalite / Kusur Oranı": "kusur oranı düşük ve kalite performansı güçlü tedarikçiler öne çıkmıştır",
        "Teslimat Hızı": "teslimat süresi düşük, hızlı teslimat yapan tedarikçiler öne çıkmıştır",
        "Üretim Hacmi": "üretim kapasitesi yüksek tedarikçiler öne çıkmıştır",
        "Denetim Sonucu": "denetim sonucu başarılı olan tedarikçiler öne çıkmıştır",
    }
    return (
        f"Bu senaryoda en yüksek ağırlık '{dominant}' kriterindedir; bu nedenle "
        f"{explanations[dominant]}. Modelin net önerisi: <b><u>{best_supplier}</b></u>."
    )


# --- RENDER PAGES ---
def render_dashboard(df: pd.DataFrame) -> None:
    st.title("Yönetici Özeti")
    st.write("Tedarik zinciri veri setinin genel görünümü ve karar destek modeli özeti.")
    st.markdown("---")

    base = supplier_product_summary(df)
    scored = add_decision_scores(base, SCENARIOS["Dengeli Senaryo"])
    best_supplier = scored.iloc[0][COL_MAP["Supplier name"]]
    
    avg_defect = df[COL_MAP['Defect rates']].mean()
    avg_lead = df[COL_MAP['Lead time']].mean()
    avg_cost = df[COL_MAP['Total Cost']].mean()
    
    best_sup_df = df[df[COL_MAP["Supplier name"]] == best_supplier]
    best_defect_delta = best_sup_df[COL_MAP['Defect rates']].mean() - avg_defect
    best_lead_delta = best_sup_df[COL_MAP['Lead time']].mean() - avg_lead
    best_cost_delta = best_sup_df[COL_MAP['Total Cost']].mean() - avg_cost

    st.subheader("Genel Metrikler")
    cols = st.columns(4)
    cols[0].metric("Toplam Kayıt", f"{len(df):,}")
    cols[1].metric("Tedarikçi Sayısı", df[COL_MAP["Supplier name"]].nunique())
    cols[2].metric("Ürün Grubu Sayısı", df[COL_MAP["Product type"]].nunique())
    cols[3].metric("En İyi Tedarikçi", best_supplier, "Dengeli Senaryo", delta_color="normal")

    st.markdown("<br>", unsafe_allow_html=True)
    st.subheader("Lider Tedarikçi Performansı (Ortalamaya Göre)")
    defect_delta_color = "#ef4444" if best_defect_delta > 0 else "#10b981"
    defect_arrow = "▲" if best_defect_delta > 0 else "▼"
    cost_delta_color = "#ef4444" if best_cost_delta > 0 else "#10b981"
    cost_arrow = "▲" if best_cost_delta > 0 else "▼"
    card_col1, card_col2 = st.columns(2)
    with card_col1:
        st.markdown(
            f"""
            <div style="border:1px solid rgba(128,128,128,0.4); border-radius:8px; padding:1.25rem 1.5rem; min-height:125px;">
                <div style="font-size:1.15rem; font-weight:600; opacity:0.9; margin-bottom:1rem;">Kusur Oranı Karşılaştırması (%)</div>
                <div style="display:flex; align-items:flex-start; gap:2rem; flex-wrap:wrap;">
                    <div style="flex:1;">
                        <div style="font-size:0.8rem; opacity:0.6; margin-bottom:0.15rem;">Genel Ortalama</div>
                        <div style="font-size:1.75rem; font-weight:800;">{avg_defect:.2f}%</div>
                    </div>
                    <div style="flex:1;">
                        <div style="font-size:0.8rem; opacity:0.6; margin-bottom:0.15rem;">{best_supplier}</div>
                        <div style="font-size:1.75rem; font-weight:800;">{best_sup_df[COL_MAP['Defect rates']].mean():.2f}%</div>
                        <div style="font-size:0.9rem; color:{defect_delta_color}; font-weight:600; margin-top:0.2rem;">{defect_arrow} {abs(best_defect_delta):.2f}% fark</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with card_col2:
        st.markdown(
            f"""
            <div style="border:1px solid rgba(128,128,128,0.4); border-radius:8px; padding:1.25rem 1.5rem; min-height:125px;">
                <div style="font-size:1.15rem; font-weight:600; opacity:0.9; margin-bottom:1rem;">Toplam Maliyet Karşılaştırması ($)</div>
                <div style="display:flex; align-items:flex-start; gap:2rem; flex-wrap:wrap;">
                    <div style="flex:1;">
                        <div style="font-size:0.8rem; opacity:0.6; margin-bottom:0.15rem;">Genel Ortalama</div>
                        <div style="font-size:1.75rem; font-weight:800;">{avg_cost:.2f}$</div>
                    </div>
                    <div style="flex:1;">
                        <div style="font-size:0.8rem; opacity:0.6; margin-bottom:0.15rem;">{best_supplier}</div>
                        <div style="font-size:1.75rem; font-weight:800;">{best_sup_df[COL_MAP['Total Cost']].mean():.2f}$</div>
                        <div style="font-size:0.9rem; color:{cost_delta_color}; font-weight:600; margin-top:0.2rem;">{cost_arrow} {abs(best_cost_delta):.2f}$ fark</div>
                    </div>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<br>", unsafe_allow_html=True)
    
    left, right = st.columns(2)
    with left:
        product_counts = df[COL_MAP["Product type"]].value_counts().reset_index()
        product_counts.columns = [COL_MAP["Product type"], "Adet"]
        fig1 = px.pie(product_counts, names=COL_MAP["Product type"], values="Adet", title="Ürün Grubu Dağılımı", hole=0.4)
        st.plotly_chart(apply_chart_theme(fig1), use_container_width=True)
    with right:
        supplier_counts = df[COL_MAP["Supplier name"]].value_counts().reset_index()
        supplier_counts.columns = [COL_MAP["Supplier name"], "İşlem Adedi"]
        fig2 = px.bar(supplier_counts, x=COL_MAP["Supplier name"], y="İşlem Adedi", title="Tedarikçi İşlem Hacmi")
        st.plotly_chart(apply_chart_theme(fig2), use_container_width=True)


def render_product_comparison(df: pd.DataFrame) -> None:
    st.title("Ürün Bazlı Karşılaştırma")
    st.write("Belirli bir ürün grubu özelinde tedarikçilerin performanslarını karşılaştırabilirsiniz.")
    st.markdown("---")
    
    product = st.selectbox("Ürün grubunu seçiniz:", sorted(df[COL_MAP["Product type"]].unique()))
    product_df = supplier_product_summary(df[df[COL_MAP["Product type"]] == product])
    scored = add_decision_scores(product_df, SCENARIOS["Dengeli Senaryo"])

    quality = scored.sort_values(COL_MAP["Defect rates"], ascending=True).iloc[0]
    speed = scored.sort_values(COL_MAP["Lead time"], ascending=True).iloc[0]
    cost = scored.sort_values(COL_MAP["Total Cost"], ascending=True).iloc[0]
    capacity = scored.sort_values(COL_MAP["Production volumes"], ascending=False).iloc[0]
    overall = scored.iloc[0]

    avg_quality = product_df[COL_MAP["Defect rates"]].mean()
    avg_speed = product_df[COL_MAP["Lead time"]].mean()
    avg_cost = product_df[COL_MAP["Total Cost"]].mean()
    avg_cap = product_df[COL_MAP["Production volumes"]].mean()

    st.subheader(f"{product.capitalize()} Kategorisi Liderleri")
    cols = st.columns(5)
    cols[0].metric("En İyi Kalite", quality[COL_MAP["Supplier name"]], f"{quality[COL_MAP['Defect rates']] - avg_quality:.2f}% (Ortalamadan)", delta_color="inverse")
    cols[1].metric("En Hızlı", speed[COL_MAP["Supplier name"]], f"{speed[COL_MAP['Lead time']] - avg_speed:.2f} Gün (Ortalamadan)", delta_color="inverse")
    cols[2].metric("En Uygun", cost[COL_MAP["Supplier name"]], f"{cost[COL_MAP['Total Cost']] - avg_cost:.2f}$ (Ortalamadan)", delta_color="inverse")
    cols[3].metric("En Yüksek Hacim", capacity[COL_MAP["Supplier name"]], f"{capacity[COL_MAP['Production volumes']] - avg_cap:.0f} Adet (Ortalamadan)", delta_color="normal")
    cols[4].metric("Genel En İyi", overall[COL_MAP["Supplier name"]], f"Skor: {overall['Karar Skoru']:.2f}", delta_color="off")

    st.subheader("Karşılaştırma Tablosu & Yetkinlik Radarı")
    
    col_tab, col_rad = st.columns([1, 1])
    with col_tab:
        display_columns = [
            COL_MAP["Supplier name"], 
            COL_MAP["Total Cost"], 
            COL_MAP["Defect rates"], 
            COL_MAP["Lead time"], 
            COL_MAP["Production volumes"],
            "Karar Skoru"
        ]
        styled_df = style_dataframe(scored[display_columns], subset=["Karar Skoru"], cmap="Greens")
        st.dataframe(styled_df, use_container_width=True, hide_index=True)
        
    with col_rad:
        fig_radar = go.Figure()
        radar_metrics = ["Maliyet Skoru", "Kalite Skoru", "Hız Skoru", "Kapasite Skoru", "Denetim Skoru"]
        colors = ["#10b981", "#3b82f6", "#f59e0b"]
        
        top_3 = scored.head(3)
        for i, (idx, row) in enumerate(top_3.iterrows()):
            fig_radar.add_trace(go.Scatterpolar(
                r=[row[m] for m in radar_metrics], 
                theta=["Maliyet(Ters)", "Kalite(Ters)", "Hız(Ters)", "Kapasite", "Denetim"], 
                fill="toself", 
                name=f"{i+1}. {row[COL_MAP['Supplier name']]}", 
                line_color=colors[i], 
                opacity=0.6 if i==0 else 0.3
            ))
        
        fig_radar.update_layout(
            title=f"İlk 3 Tedarikçi Yetkinlik Radarı", 
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            margin=dict(l=90, r=90, t=60, b=60)
        )
        st.plotly_chart(apply_chart_theme(fig_radar), use_container_width=True, config={'displayModeBar': True})


def render_scenario_analysis(df: pd.DataFrame) -> None:
    st.title("Senaryo Analizi")
    st.write("Ağırlıkları değiştirerek kendi stratejinize en uygun tedarikçiyi bulabilirsiniz.")
    st.markdown("---")
    
    suggestion_container = st.container()
    st.markdown("<br>", unsafe_allow_html=True)
    
    st.subheader("Analiz Parametreleri")
    
    col_params1, col_params2 = st.columns(2)
    with col_params1:
        product_options = ["Tüm ürün grupları"] + sorted(df[COL_MAP["Product type"]].unique())
        selected_product = st.selectbox("Kapsam:", product_options)
    with col_params2:
        scenario_name = st.selectbox("Hazır Strateji Seç:", list(SCENARIOS.keys()))
        
    scenario_weights = SCENARIOS[scenario_name]

    col_weights, col_chart = st.columns([1, 3])
    
    with col_weights:
        st.write("**Senaryo Ağırlıkları:**")
        raw_weights = {}
        for key, value in scenario_weights.items():
            raw_weights[key] = st.number_input(key, 0, 100, int(value), 5)

        total_weight = sum(raw_weights.values())
        
        # Determine button state
        can_apply = (total_weight == 100)
        if not can_apply:
            st.error(f"Toplam 100 olmalıdır. Şuan: {total_weight}")
        
        apply_clicked = st.button("Uygula", type="primary", disabled=not can_apply, use_container_width=True)

    # Initialize applied weights in session state if missing
    if "applied_weights" not in st.session_state:
        st.session_state.applied_weights = SCENARIOS["Dengeli Senaryo"]
        
    if apply_clicked and can_apply:
        st.session_state.applied_weights = raw_weights.copy()
        
    weights = st.session_state.applied_weights

    scoped_df = df if selected_product == "Tüm ürün grupları" else df[df[COL_MAP["Product type"]] == selected_product]
    base = supplier_product_summary(scoped_df)
    
    if selected_product == "Tüm ürün grupları":
        base = (
            base.groupby(COL_MAP["Supplier name"], as_index=False)
            .agg(
                **{
                    COL_MAP["Lead time"]: (COL_MAP["Lead time"], "mean"),
                    COL_MAP["Manufacturing costs"]: (COL_MAP["Manufacturing costs"], "mean"),
                    COL_MAP["Shipping costs"]: (COL_MAP["Shipping costs"], "mean"),
                    COL_MAP["Total Cost"]: (COL_MAP["Total Cost"], "mean"),
                    COL_MAP["Production volumes"]: (COL_MAP["Production volumes"], "mean"),
                    COL_MAP["Defect rates"]: (COL_MAP["Defect rates"], "mean"),
                    COL_MAP["Inspection Score"]: (COL_MAP["Inspection Score"], "mean"),
                    "Kayıt Sayısı": ("Kayıt Sayısı", "sum" if "Kayıt Sayısı" in base.columns else "count"),
                }
            )
        )
        base[COL_MAP["Product type"]] = "Karma Portföy"

    scored = add_decision_scores(base, weights)
    best = scored.iloc[0]

    with suggestion_container:
        html_comment = decision_comment(weights, best[COL_MAP["Supplier name"]])
        st.markdown(
            f"<div style='padding:1rem; border-radius:0.5rem; background-color:rgba(59, 130, 246, 0.1); border: 1px solid #3b82f6; margin-bottom: 0.5rem;'>"
            f"{html_comment}</div>", 
            unsafe_allow_html=True
        )

    with col_chart:
        fig_bar = px.bar(scored.head(10), x=COL_MAP["Supplier name"], y="Karar Skoru", color="Karar Skoru", color_continuous_scale=["#93c5fd", "#3b82f6", "#1e3a8a"], title="Lider Tablosu (En İyi 10)")
        fig_bar.update_layout(margin=dict(t=30, b=0, l=0, r=0))
        st.plotly_chart(apply_chart_theme(fig_bar), use_container_width=True)

    st.subheader("Sonuç Tablosu")
    st.dataframe(style_dataframe(scored, subset=["Karar Skoru"], cmap="Blues"), use_container_width=True, hide_index=True)


def render_portfolio_analysis(df: pd.DataFrame) -> None:
    st.title("Portföy Analizi")
    st.write("Tedarikçilerin genel performansı ve zayıf/güçlü olduğu alanları analiz edebilirsiniz.")
    st.markdown("---")
    
    portfolio = portfolio_summary(df)
    
    supplier = st.selectbox("Analiz Edilecek Tedarikçi:", portfolio[COL_MAP["Supplier name"]].tolist())
    selected = portfolio[portfolio[COL_MAP["Supplier name"]] == supplier].iloc[0]
    rank = int(portfolio.index[portfolio[COL_MAP["Supplier name"]] == supplier][0]) + 1

    supplier_products = supplier_product_summary(df[df[COL_MAP["Supplier name"]] == supplier])
    product_scored = add_decision_scores(supplier_products, SCENARIOS["Dengeli Senaryo"])
    
    strong = product_scored.iloc[0]
    weak = product_scored.iloc[-1]
    
    # Evaluation box at top
    top_threshold = max(1, int(np.ceil(len(portfolio) * 0.3)))
    if rank <= top_threshold:
        html_text = f"<b>Değerlendirme:</b> Bu tedarikçi portföyde en üst dilimde ({rank}. sırada). <b><u>Uzun vadeli stratejik ortaklık için uygundur.</u></b>"
        st.markdown(f"<div style='padding:1rem; border-radius:0.5rem; background-color:rgba(16, 185, 129, 0.1); border: 1px solid #10b981; color: var(--text-color); margin-bottom: 1.5rem;'> {html_text}</div>", unsafe_allow_html=True)
    else:
        html_text = f"<b>Değerlendirme:</b> Bu tedarikçi portföyde {rank}. sırada. <b><u>Sadece belirli spesifik ürünler için tercih edilmeli, genel ortaklık için riski gözden geçirilmelidir.</u></b>"
        st.markdown(f"<div style='padding:1rem; border-radius:0.5rem; background-color:rgba(239, 68, 68, 0.1); border: 1px solid #ef4444; color: var(--text-color); margin-bottom: 1.5rem;'> {html_text}</div>", unsafe_allow_html=True)

    st.subheader("Tedarikçi Karnesi")
    cols = st.columns(5)
    cols[0].metric("Portföy Skoru", f"{selected['Portföy Skoru']:.2f}", f"Genel Sıra: {rank}")
    col_defect = f"Ortalama {COL_MAP['Defect rates']}"
    col_lead = f"Ortalama {COL_MAP['Lead time']}"
    col_cost = f"Ortalama {COL_MAP['Total Cost']}"

    cols[1].metric("Ort. Kusur", f"{selected[col_defect]:.2f}%")
    cols[2].metric("Ort. Teslimat", f"{selected[col_lead]:.2f} Gün")
    cols[3].metric("Ort. Maliyet", f"{selected[col_cost]:.2f}$")
    cols[4].metric("Geçiş Oranı", f"{selected['Denetim Geçme Oranı (%)']:.1f}%")

    st.markdown("---")
    
    left, right = st.columns(2)
    with left:
        radar_metrics = ["Maliyet Skoru", "Kalite Skoru", "Hız Skoru", "Kapasite Skoru", "Denetim Skoru"]
        fig_radar = go.Figure()
        
        fig_radar.add_trace(go.Scatterpolar(
            r=[selected[m] for m in radar_metrics], 
            theta=["Maliyet(Ters)", "Kalite(Ters)", "Hız(Ters)", "Kapasite", "Denetim"], 
            fill="toself", name=supplier, line_color="#10b981"
        ))
        top_supplier = portfolio.iloc[0]
        if top_supplier[COL_MAP["Supplier name"]] != supplier:
            fig_radar.add_trace(go.Scatterpolar(
                r=[top_supplier[m] for m in radar_metrics], 
                theta=["Maliyet(Ters)", "Kalite(Ters)", "Hız(Ters)", "Kapasite", "Denetim"], 
                fill="toself", name=f"Lider: {top_supplier[COL_MAP['Supplier name']]}", line_color="#9ca3af", opacity=0.7
            ))
            
        fig_radar.update_layout(
            title="Kriter Yetkinlik Radarı (100 = En İyi)", 
            polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
            margin=dict(l=90, r=90, t=60, b=60)
        )
        st.plotly_chart(apply_chart_theme(fig_radar), use_container_width=True, config={'displayModeBar': True})
        
    with right:
        fig_bar = px.bar(portfolio, x=COL_MAP["Supplier name"], y="Portföy Skoru", title="Tedarikçi Bazlı Genel Skor Dağılımı", color="Portföy Skoru", color_continuous_scale=["#93c5fd", "#3b82f6", "#1e3a8a"])
        selected_score = portfolio.loc[portfolio[COL_MAP["Supplier name"]] == supplier, "Portföy Skoru"].values[0]
        fig_bar.add_annotation(
            x=supplier, y=selected_score, text="Seçilen", showarrow=True, 
            arrowhead=2, arrowsize=1, arrowwidth=2, arrowcolor="#ef4444", yshift=10
        )
        st.plotly_chart(apply_chart_theme(fig_bar), use_container_width=True)


def render_dataset(df: pd.DataFrame) -> None:
    st.title("Veri Seti")
    st.write("Kendi tedarikçi CSV dosyanızı yükleyerek tüm analizleri güncelleyebilirsiniz.")
    st.markdown("---")
    
    st.subheader("Sisteme Yeni Veri Yükle")
    uploaded_file = st.file_uploader("Kendi CSV dosyanızı yükleyin", type=["csv"])
    if uploaded_file is not None:
        st.session_state["uploaded_file_bytes"] = uploaded_file.getvalue()
        st.success("Yeni veri seti başarıyla sisteme yüklendi! Lütfen sol menüden analiz modüllerine geçiş yapın.")
    elif "uploaded_file_bytes" in st.session_state:
        st.success("Şu anda sisteme sizin yüklediğiniz özel veri seti tanımlı.")
        if st.button("Özel Veriyi Temizle (Varsayılana Dön)"):
            del st.session_state["uploaded_file_bytes"]
            st.rerun()

    st.markdown("---")
    st.subheader("Mevcut Veri Seti Görüntüsü")
    st.dataframe(style_dataframe(df, subset=[COL_MAP["Total Cost"], COL_MAP["Defect rates"], COL_MAP["Lead time"]], cmap="Blues"), use_container_width=True, hide_index=True)
    st.download_button(
        label="Temizlenmiş (İşlenmiş) CSV İndir", 
        data=df.to_csv(index=False).encode("utf-8"), 
        file_name="cleaned_supply_chain_data.csv", 
        mime="text/csv",
        use_container_width=True
    )


def render_about() -> None:
    st.title("Proje Hakkında")
    st.write("""
    Bu uygulama, tedarikçi seçimi problemini maliyet, kalite, teslimat süresi, üretim hacmi
    ve denetim sonucu kriterleriyle değerlendiren bir Karar Destek Sistemi prototipidir.

    Sistem, farklı ölçekteki kriterleri 0-100 aralığına normalize eder ve kullanıcı tarafından
    belirlenen ağırlıklara göre Decision Score hesaplar. Böylece karar verici, yalnızca tek
    bir kritere göre değil, dengeli ve açıklanabilir bir skor üzerinden tedarikçi seçimi yapabilir.

    Uygulama; Dashboard, Ürün Bazlı Karşılaştırma, Senaryo Analizi, Tedarikçi Analizi ve
    Veri Seti sayfalarından oluşur. Bu sayfalarda hem genel veri görünümü hem de ürün grubu
    ve tedarikçi bazlı karar destek çıktıları sunulur.

    Amaç, tedarikçi seçim sürecini daha şeffaf, ölçülebilir ve veriye dayalı hale getirmektir.
    """)

    st.markdown("---")
    st.subheader("Proje Raporu")

    if REPORT_PDF_PATH.exists():
        pdf_bytes = REPORT_PDF_PATH.read_bytes()
        base64_pdf = base64.b64encode(pdf_bytes).decode("utf-8")
        st.markdown(
            f"""
            <iframe
                src="data:application/pdf;base64,{base64_pdf}"
                width="100%"
                height="700px"
                style="border: 1px solid rgba(128,128,128,0.3); border-radius: 8px;">
            </iframe>
            """,
            unsafe_allow_html=True,
        )
        st.download_button(
            label="PDF Raporu İndir",
            data=pdf_bytes,
            file_name="tedarikci-secimi-kds-proje-raporu.pdf",
            mime="application/pdf",
            use_container_width=True,
        )
    else:
        st.info("PDF raporu göstermek için dosyayı `docs/tedarikci-secimi-kds-proje-raporu.pdf` yoluna ekleyin.")


def configure_page() -> None:
    st.set_page_config(page_title=APP_TITLE, layout="wide", initial_sidebar_state="expanded")
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;800&display=swap');
        
        /* 1. Global Font Family */
        *:not([class*="material"]):not([data-testid="stIconMaterial"]):not(svg) {
            font-family: 'Inter', sans-serif !important;
        }
        
        /* Fix for Streamlit Native Icons (like the hamburger menu) */
        [class*="material"], [data-testid="stIconMaterial"] {
            font-family: 'Material Symbols Rounded', 'Material Icons', sans-serif !important;
        }
        
        .block-container { padding-top: 1rem !important; padding-bottom: 3rem; }
        hr { margin-top: 0.5rem !important; margin-bottom: 1.5rem !important; }
        
        /* 2. Safe Typography Hierarchy mapping to Streamlit components (Theme Aware) */
        .stMarkdown h1 { font-size: 2.25rem !important; font-weight: 800 !important; margin-bottom: 0 !important; padding-bottom: 0 !important; margin-top: 0 !important; }
        .stMarkdown h2 { font-size: 1.75rem !important; font-weight: 600 !important; margin-bottom: 0.5rem; margin-top: 1rem; }
        .stMarkdown h3 { font-size: 1.25rem !important; font-weight: 600 !important; margin-bottom: 0.5rem; }
        .stMarkdown p { font-size: 1rem !important; font-weight: 400 !important; line-height: 1.5; margin-top: 0.25rem !important; }
        
        /* 3. Metric Cards Flat Styling - Stronger Borders & Equal Heights */
        [data-testid="stMetric"] {
            background-color: transparent !important;
            border-radius: 8px !important;
            padding: 1rem !important;
            border: 1px solid rgba(128, 128, 128, 0.4) !important;
            box-shadow: 0 1px 3px rgba(0,0,0,0.05);
            min-height: 125px !important; /* Force equal height */
            display: flex !important;
            flex-direction: column !important;
            justify-content: center !important;
        }
        /* Increased Metric Label Font Size */
        [data-testid="stMetricLabel"] > div { font-size: 1.15rem !important; font-weight: 600 !important; margin-bottom: 0.25rem; opacity: 0.9; }
        [data-testid="stMetricValue"] { font-size: 1.75rem; font-weight: 800; color: var(--text-color); }
        [data-testid="stMetricDelta"] svg { stroke-width: 3px; }
        
        /* Make Streamlit top header solid */
        header[data-testid="stHeader"] { 
            background-color: var(--background-color) !important; 
            z-index: 999998 !important;
        }
        
        /* ----------------------------------- */
        /* --- SIDEBAR MENU CUSTOMIZATION --- */
        /* ----------------------------------- */
        
        /* 4. Sidebar override (Sync with Streamlit Theme) */
        section[data-testid="stSidebar"] {
            background-color: gba(128, 128, 128, 0.3) !important;
            z-index: 999999 !important; !important;
            border-right: 1px solid rgba(128, 128, 128, 0.3) !important;
            z-index: 999999 !important;
        }
        section[data-testid="stSidebar"] > div {
            background-color: var(--background-color) !important;
        }
        
        /* Sidebar Logo/Title spacing */
        .sidebar-title {
            text-align: left !important;
            font-size: 1.5rem !important;
            font-weight: 800 !important;
            color: var(--text-color) !important;
            margin-bottom: 1.5rem !important;
            margin-top: -2rem !important;
            padding-left: 0.5rem !important;
        }

        /* 5. Sidebar buttons left aligned */
        [data-testid="stSidebar"] button {
            border-radius: 6px !important;
            text-align: left !important;
            display: flex !important;
            justify-content: flex-start !important;
            padding-left: 1rem !important;
            font-weight: 600 !important;
            border: none !important;
            transition: all 0.2s ease !important;
            margin-bottom: 0.25rem !important;
            width: 100% !important;
        }
        [data-testid="stSidebar"] button div, [data-testid="stSidebar"] button p {
            text-align: left !important;
            width: 100% !important;
        }
        
        button[kind="primary"] {
            background-color: #10b981 !important; /* Green primary indicator */
            color: white !important;
            border: none !important;
        }
        button[kind="primary"] p {
            color: white !important;
        }
        button[kind="primary"]:hover {
            background-color: #059669 !important;
        }
        
        [data-testid="stSidebar"] button[kind="secondary"] {
            background: transparent !important;
        }
        
        [data-testid="stSidebar"] button[kind="secondary"]:hover {
            background: rgba(128, 128, 128, 0.2) !important;
        }
        
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    configure_page()
    
    st.sidebar.markdown("<div class='sidebar-title'>KDS Portal</div>", unsafe_allow_html=True)
    
    df, warnings = load_data()
    for warning in warnings:
        st.sidebar.warning(warning)

    if "current_page" not in st.session_state:
        st.session_state.current_page = "Dashboard"

    pages = [
        "Dashboard",
        "Ürün Bazlı Karşılaştırma",
        "Senaryo Analizi",
        "Tedarikçi Analizi",
        "Veri Seti",
        "Proje Hakkında",
    ]

    for p in pages:
        is_active = (st.session_state.current_page == p)
        if st.sidebar.button(p, use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state.current_page = p
            st.rerun()

    page = st.session_state.current_page

    if page == "Dashboard":
        render_dashboard(df)
    elif page == "Ürün Bazlı Karşılaştırma":
        render_product_comparison(df)
    elif page == "Senaryo Analizi":
        render_scenario_analysis(df)
    elif page == "Tedarikçi Analizi":
        render_portfolio_analysis(df)
    elif page == "Veri Seti":
        render_dataset(df)
    else:
        render_about()


if __name__ == "__main__":
    main()
