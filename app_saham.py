import streamlit as st
import yfinance as yf
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# Konfigurasi Halaman Browser
st.set_page_config(page_title="BEI Stock Movement Detector v2.0", layout="wide", page_icon="📈")

st.title("📈 Pendeteksi Pergerakan Saham Indonesia (BEI) v2.0")
st.markdown("Dilengkapi **Preset Watchlist (LQ45 & Under 100)**, **Filter Harga**, dan **Deteksi Akumulasi/Likuiditas**.")

# Preset Daftar Saham
WATCHLIST_PRESETS = {
    "LQ45 & Blue Chip": [
        "BBCA", "BBRI", "BMRI", "BBNI", "TLKM", "ASII", "UNVR", "ICBP", "INDF", "KLBF",
        "ADRO", "PTBA", "ITMG", "ANTM", "INCO", "MDKA", "AMMN", "BRMS", "MEDC", "PGAS",
        "CPIN", "JPFA", "UNTR", "AKRA", "BRPT", "SMGR", "INTP", "EXCL", "ISAT", "TOWR"
    ],
    "Pantauan Under 100 / Gorengan Aktif": [
        "GOTO", "BUMI", "BRMS", "DEWA", "ENRG", "BIPI", "KPIG", "MLPL", "REAL", "ZATA",
        "WMUU", "NANO", "NEST", "LUCK", "FIRE", "TRAM", "KIJA", "PWON", "BSDE", "DILD",
        "WIKA", "WSKT", "ADHI", "PTPP", "DOID", "BAPA", "ATAP", "KAEF", "IRRA", "CARE"
    ],
    "Gabungan Semua": []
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
            "Masukkan Kode Saham (pisahkan dengan koma, tanpa .JK):",
            value="BBCA, BBRI, GOTO, BUMI, NANO, NEST",
            height=100
        )
        tickers_list = [x.strip().upper() for x in ticker_input.split(",") if x.strip()]
    else:
        tickers_list = WATCHLIST_PRESETS[preset_choice]
        st.caption(f"Total saham dalam kategori ini: **{len(tickers_list)} emiten**")

    st.divider()
    st.header("🎯 2. Filter Screening")
    only_under_100 = st.checkbox("🔥 Hanya Saham ≤ Rp100", value=False)
    max_price = st.number_input("Atau Batas Maksimal Harga (Rp):", min_value=50, value=100000, step=50, disabled=only_under_100)
    min_vol_ratio = st.slider("Minimal Volume Spike (x rata-rata 20 hari):", 0.5, 5.0, 1.0, 0.1)
    min_turnover_m = st.number_input("Minimal Nilai Transaksi (Juta Rp/hari):", min_value=0, value=100, step=50)
    only_accumulation = st.checkbox("💰 Hanya Tampilkan CMF Positif (Akumulasi)", value=False)
    period = st.selectbox("Rentang Data Historis:", ["3mo", "6mo", "1y"], index=1)

# Fungsi Hitung Indikator Teknikal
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
    df['Turnover_M'] = (df['Close'] * df['Volume']) / 1_000_000  # Dalam Juta Rupiah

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

if st.button("🔄 Refresh & Scan Ulang", type="primary"):
    st.cache_data.clear()

df_results, all_data = fetch_and_scan(tickers_list, period)

if not df_results.empty:
    # Terapkan Filter dari Sidebar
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

    st.subheader(f"📊 Hasil Screening ({len(df_filtered)} dari {len(df_results)} saham lolos filter)")
    st.dataframe(
        df_filtered.style.format({
            "Harga": "{:,.0f}",
            "Change (%)": "{:+.2f}%",
            "Nilai (Juta)": "{:,.0f} jt",
            "Vol Ratio": "{:.2f}x",
            "CMF (20)": "{:+.3f}",
            "MFI (14)": "{:.1f}"
        }),
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # Grafik Interaktif
    st.subheader("🔍 Analisis Grafik Mendalam")
    chart_options = df_filtered["Kode"].tolist() if not df_filtered.empty else df_results["Kode"].tolist()
    selected_stock = st.selectbox("Pilih saham untuk melihat chart:", chart_options)

    if selected_stock and selected_stock in all_data:
        df_chart = all_data[selected_stock].tail(90)

        fig = make_subplots(
            rows=3, cols=1, shared_xaxes=True,
            vertical_spacing=0.05,
            row_heights=[0.55, 0.22, 0.23],
            subplot_titles=(f"{selected_stock} - Harga & Moving Average", "Volume Transaksi", "Money Flow Index (MFI 14)")
        )

        fig.add_trace(go.Candlestick(
            x=df_chart.index, open=df_chart['Open'], high=df_chart['High'],
            low=df_chart['Low'], close=df_chart['Close'], name="Harga"
        ), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['EMA5'], line=dict(color='orange', width=1.5), name="EMA 5"), row=1, col=1)
        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MA20'], line=dict(color='blue', width=1.5), name="MA 20"), row=1, col=1)

        vol_colors = ['#26a69a' if c >= o else '#ef5350' for c, o in zip(df_chart['Close'], df_chart['Open'])]
        fig.add_trace(go.Bar(x=df_chart.index, y=df_chart['Volume'], marker_color=vol_colors, name="Volume"), row=2, col=1)

        fig.add_trace(go.Scatter(x=df_chart.index, y=df_chart['MFI'], line=dict(color='purple', width=1.5), name="MFI (14)"), row=3, col=1)
        fig.add_hline(y=80, line_dash="dash", line_color="red", row=3, col=1)
        fig.add_hline(y=20, line_dash="dash", line_color="green", row=3, col=1)

        fig.update_layout(height=750, xaxis_rangeslider_visible=False, template="plotly_dark", margin=dict(l=20, r=20, t=40, b=20))
        st.plotly_chart(fig, use_container_width=True)
else:
    st.warning("Tidak ada data yang berhasil diambil.")