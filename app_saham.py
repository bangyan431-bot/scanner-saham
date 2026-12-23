import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Konfigurasi Halaman
st.set_page_config(
    page_title="BEI Stock Detector v3.0",
    layout="wide",
    page_icon="📈",
    initial_sidebar_state="collapsed"  # Agar di HP langsung fokus ke konten
)

# Sedikit CSS agar kartu metrik rapi di layar HP
st.markdown("""
    <style>
    div[data-testid="stMetric"] {
        background-color: rgba(128, 128, 128, 0.1);
        border: 1px solid rgba(128, 128, 128, 0.2);
        padding: 10px 14px;
        border-radius: 10px;
    }
    </style>
""", unsafe_allow_html=True)

st.title("📈 BEI Stock Detector v3.0")
st.caption("Screening otomatis **Akumulasi (CMF/MFI)**, **Volume Spike**, dan **Breakout** — nyaman di HP & PC.")

# Preset Daftar Saham
WATCHLIST_PRESETS = {
    "Gabungan Semua": [],
    "Pantauan Under 100 / Gorengan Aktif": [
        "GOTO", "BUMI", "BRMS", "DEWA", "ENRG", "BIPI", "KPIG", "MLPL", "REAL", "ZATA",
        "WMUU", "NANO", "NEST", "LUCK", "FIRE", "TRAM", "KIJA", "PWON", "BSDE", "DILD",
        "WIKA", "WSKT", "ADHI", "PTPP", "DOID", "BAPA", "ATAP", "KAEF", "IRRA", "CARE"
    ],
    "LQ45 & Blue Chip": [
        "BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "UNVR", "ICBP", "INDF", "KLBF",
        "ADRO", "PTBA", "ITMG", "ANTM", "INCO", "MDKA", "AMMN", "BRMS", "MEDC", "PGAS",
        "CPIN", "JPFA", "UNTR", "AKRA", "BRPT", "SMGR", "INTP", "EXCL", "ISAT", "TOWR"
    ]
}
WATCHLIST_PRESETS["Gabungan Semua"] = sorted(list(set(
    WATCHLIST_PRESETS["LQ45 & Blue Chip"] + WATCHLIST_PRESETS["Pantauan Under 100 / Gorengan Aktif"]
)))

# Sidebar Kontrol
with st.sidebar:
    st.header("⚙️ 1. Pilih Watchlist")
    preset_choice = st.selectbox("Kategori Saham:", list(WATCHLIST_PRESETS.keys()) + ["Custom Input"])

    if preset_choice == "Custom Input":
        ticker_input = st.text_area(
            "Kode Saham (pisahkan koma, tanpa .JK):",
            value="BBCA, BBRI, GOTO, BUMI, NANO, NEST",
            height=100
        )
        tickers_list = [x.strip().upper() for x in ticker_input.split(",") if x.strip()]
    else:
        tickers_list = WATCHLIST_PRESETS[preset_choice]
        st.caption(f"Total: **{len(tickers_list)} emiten**")

    st.divider()
    st.header("🎯 2. Filter Screening")
    only_under_100 = st.checkbox("🔥 Hanya Saham ≤ Rp100", value=False)
    max_price = st.number_input("Maksimal Harga (Rp):", min_value=50, value=100000, step=50, disabled=only_under_100)
    min_vol_ratio = st.slider("Min. Volume Spike (x MA20):", 0.5, 5.0, 1.0, 0.1)
    min_turnover_m = st.number_input("Min. Nilai Transaksi (Juta Rp):", min_value=0, value=100, step=50)
    only_accumulation = st.checkbox("💰 Hanya CMF Positif (Akumulasi)", value=False)
    period = st.selectbox("Rentang Data:", ["3mo", "6mo", "1y"], index=1)

# Fungsi Hitung Indikator
def calculate_indicators(df):
    if len(df) < 25:
        return None
    if isinstance(df.columns, pd.MultiIndex):
        df.columns = df.columns.get_level_values(0)

    df = df.copy()
    df['EMA5'] = df['Close'].ewm(span=5, adjust=False).mean()
    df['MA20'] = df['Close'].rolling(window=20).mean()
    df['Vol_MA20'] = df['Volume'].rolling(window=20).mean()
    df['Vol_Ratio'] = np.where(df['Vol_MA20'] > 0, df['Volume'] / df['Vol_MA20'], 0)
    df['Turnover_M'] = (df['Close'] * df['Volume']) / 1_000_000

    # Chaikin Money Flow (CMF - 20)
    mfm = np.where(
        (df['High'] - df['Low']) != 0,
        ((df['Close'] - df['Low']) - (df['High'] - df['Close'])) / (df['High'] - df['Low']),
        0
    )
    mfv = mfm * df['Volume']
    df['CMF'] = pd.Series(mfv, index=df.index).rolling(20).sum() / df['Volume'].rolling(20).sum()

    # Money Flow Index (MFI - 14)
    typical_price = (df['High'] + df['Low'] + df['Close']) / 3
    raw_money_flow = typical_price * df['Volume']
    price_diff = typical_price.diff()
    pos_flow = np.where(price_diff > 0, raw_money_flow, 0)
    neg_flow = np.where(price_diff < 0, raw_money_flow, 0)
    pos_mf = pd.Series(pos_flow, index=df.index).rolling(14).sum()
    neg_mf = pd.Series(neg_flow, index=df.index).rolling(14).sum()
    mfi_ratio = np.where(neg_mf != 0, pos_mf / neg_mf, 100)
    df['MFI'] = 100 - (100 / (1 + mfi_ratio))

    return df

@st.cache_data(ttl=900)
def fetch_and_scan(tickers, period):
    results = []
    stock_data = {}
    progress = st.progress(0, text="Memulai pemindaian...")

    for i, t in enumerate(tickers):
        ticker = t.strip().upper()
        if not ticker.endswith(".JK"):
            ticker += ".JK"
        progress.progress((i + 1) / len(tickers), text=f"Memindai {ticker.replace('.JK', '')} ({i+1}/{len(tickers)})...")
        try:
            df = yf.download(ticker, period=period, progress=False)
            if df.empty or len(df) < 25:
                continue
            df = calculate_indicators(df)
            if df is None:
                continue

            last = df.iloc[-1]
            prev = df.iloc[-2]
            chg_pct = ((last['Close'] - prev['Close']) / prev['Close']) * 100

            signals = []
            if last['Vol_Ratio'] >= 1.5:
                signals.append("🔥 Vol Spike")
            if last['CMF'] > 0.05:
                signals.append("💰 Akumulasi")
            if last['MFI'] < 30:
                signals.append("🟢 Oversold")
            if last['Close'] > last['EMA5'] and prev['Close'] <= prev['EMA5']:
                signals.append("🚀 Cross EMA5")
            if last['Close'] > last['MA20'] and prev['Close'] <= prev['MA20']:
                signals.append("📈 Breakout MA20")

            status = " | ".join(signals) if signals else "Netral"

            results.append({
                "Kode": ticker.replace(".JK", ""),
                "Harga": float(last['Close']),
                "Change (%)": float(chg_pct),
                "Nilai (Juta)": float(last['Turnover_M']),
                "Vol Ratio": float(last['Vol_Ratio']),
                "CMF (20)": float(last['CMF']),
                "MFI (14)": float(last['MFI']),
                "Sinyal Deteksi": status
            })
            stock_data[ticker.replace(".JK", "")] = df
        except Exception:
            continue

    progress.empty()
    return pd.DataFrame(results), stock_data

# Fungsi Pewarnaan Tabel
def color_pos_neg(val):
    if isinstance(val, (int, float)):
        if val > 0:
            return "color: #00c853; font-weight: bold;"
        elif val < 0:
            return "color: #ff5252; font-weight: bold;"
    return ""

# Tombol Refresh di bagian atas agar mudah dijangkau di HP
col_btn, col_info = st.columns([1, 3])
with col_btn:
    if st.button("🔄 Scan Ulang", type="primary", use_container_width=True):
        st.cache_data.clear()
with col_info:
    st.caption(f"Watchlist aktif: **{preset_choice}** ({len(tickers_list)} emiten) • Tekan ikon `>` di kiri atas untuk filter.")

df_results, all_data = fetch_and_scan(tickers_list, period)

if not df_results.empty:
    # Terapkan Filter
    df_filtered = df_results.copy()
    if only_under_100:
        df_filtered = df_filtered[df_filtered["Harga"] <= 100]
    else:
        df_filtered = df_filtered[df_filtered["Harga"] <= max_price]

    df_filtered = df_filtered[
        (df_filtered["Vol Ratio"] >= min_vol_ratio) &
        (df_filtered["Nilai (Juta)"] >= min_turnover_m)
    ]

    if only_accumulation:
        df_filtered = df_filtered[df_filtered["CMF (20)"] > 0]

    df_filtered = df_filtered.sort_values(by="Vol Ratio", ascending=False)

    # Baris Kartu Metrik
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Lolos Filter", f"{len(df_filtered)}", f"dari {len(df_results)}")
    m2.metric("🔥 Vol Spike (≥1.5x)", f"{(df_filtered['Vol Ratio'] >= 1.5).sum()}")
    m3.metric("💰 Akumulasi (CMF+)", f"{(df_filtered['CMF (20)'] > 0.05).sum()}")
    m4.metric("🟢 Oversold (MFI<30)", f"{(df_filtered['MFI (14)'] < 30).sum()}")

    # Sistem 3 Tab
    tab1, tab2, tab3 = st.tabs(["📊 Screener", "🔍 Chart & Detail", "⚡ Ringkasan Sinyal"])

    with tab1:
        if not df_filtered.empty:
            styled_df = (
                df_filtered.style
                .format({
                    "Harga": "{:,.0f}",
                    "Change (%)": "{:+.2f}%",
                    "Nilai (Juta)": "{:,.0f} jt",
                    "Vol Ratio": "{:.2f}x",
                    "CMF (20)": "{:+.3f}",
                    "MFI (14)": "{:.1f}"
                })
                .map(color_pos_neg, subset=["Change (%)", "CMF (20)"])
            )
            st.dataframe(styled_df, use_container_width=True, hide_index=True)

            # Tombol Download CSV
            csv_data = df_filtered.to_csv(index=False).encode("utf-8")
            st.download_button(
                label="📥 Download Hasil Screening (CSV)",
                data=csv_data,
                file_name="hasil_screening_bei.csv",
                mime="text/csv"
            )
        else:
            st.info("Tidak ada saham yang cocok dengan filter saat ini. Longgarkan filter melalui menu `>` di kiri atas.")

    with tab2:
        chart_options = df_filtered["Kode"].tolist() if not df_filtered.empty else df_results["Kode"].tolist()
        selected_stock = st.selectbox("Pilih saham untuk melihat grafik:", chart_options)

        if selected_stock and selected_stock in all_data:
            row_info = df_results[df_results["Kode"] == selected_stock].iloc[0]
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Harga", f"Rp{row_info['Harga']:,.0f}", f"{row_info['Change (%)']:+.2f}%")
            c2.metric("Vol Ratio", f"{row_info['Vol Ratio']:.2f}x")
            c3.metric("CMF (20)", f"{row_info['CMF (20)']:+.3f}")
            c4.metric("MFI (14)", f"{row_info['MFI (14)']:.1f}")
            st.caption(f"**Sinyal:** {row_info['Sinyal Deteksi']}")

            df_chart = all_data[selected_stock].tail(90)
            fig = make_subplots(
                rows=3, cols=1, shared_xaxes=True,
                vertical_spacing=0.06,
                row_heights=[0.55, 0.22, 0.23],
                subplot_titles=(f"{selected_stock} - Harga & MA", "Volume", "MFI (14)")
            )

            fig.add_trace(go.Candlestick(
                x=df_chart.index, open=df_chart['Open'], high=df_chart['High'],
                low=df_chart['Low'], close=df_chart['Close'], name="Harga"
            ), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA5'], line=dict(color='orange', width=1.5), name="EMA 5"), row=1, col=1)
            fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MA20'], line=dict(color='#29b6f6', width=1.5), name="MA 20"), row=1, col=1)

            vol_colors = ['#26a69a' if c >= o else '#ef5350' for c, o in zip(df_chart['Close'], df_chart['Open'])]
            fig.add_trace(go.Bar(x=df_chart.index, y=df_chart['Volume'], marker_color=vol_colors, name="Volume"), row=2, col=1)

            fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MFI'], line=dict(color='#ab47bc', width=1.5), name="MFI (14)"), row=3, col=1)
            fig.add_hline(y=80, line_dash="dash", line_color="red", row=3, col=1)
            fig.add_hline(y=20, line_dash="dash", line_color="green", row=3, col=1)

            fig.update_layout(
                height=650,
                xaxis_rangeslider_visible=False,
                template="plotly_dark",
                margin=dict(l=10, r=10, t=35, b=10),
                legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1)
            )
            st.plotly_chart(fig, use_container_width=True)

    with tab3:
        st.subheader("🔥 Top Volume Spike (≥ 1.5x)")
        df_spike = df_filtered[df_filtered["Vol Ratio"] >= 1.5][["Kode", "Harga", "Change (%)", "Vol Ratio", "Sinyal Deteksi"]]
        if not df_spike.empty:
            st.dataframe(df_spike.style.format({"Harga": "{:,.0f}", "Change (%)": "{:+.2f}%", "Vol Ratio": "{:.2f}x"}).map(color_pos_neg, subset=["Change (%)"]), use_container_width=True, hide_index=True)
        else:
            st.write("Belum ada saham dengan Volume Spike ≥ 1.5x pada filter ini.")

        st.subheader("💰 Top Akumulasi (CMF > 0.05)")
        df_akum = df_filtered[df_filtered["CMF (20)"] > 0.05].sort_values(by="CMF (20)", ascending=False)[["Kode", "Harga", "Change (%)", "CMF (20)", "MFI (14)"]]
        if not df_akum.empty:
            st.dataframe(df_akum.style.format({"Harga": "{:,.0f}", "Change (%)": "{:+.2f}%", "CMF (20)": "{:+.3f}", "MFI (14)": "{:.1f}"}).map(color_pos_neg, subset=["Change (%)", "CMF (20)"]), use_container_width=True, hide_index=True)
        else:
            st.write("Belum ada saham dengan CMF > 0.05 pada filter ini.")
else:
    st.warning("Tidak ada data yang berhasil diambil. Coba tekan tombol Scan Ulang.")
