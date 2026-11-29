import io

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

INDEX_URLS = {
    "Nifty 50": "https://www.niftyindices.com/IndexConstituent/ind_nifty50list.csv",
    "Nifty 100": "https://www.niftyindices.com/IndexConstituent/ind_nifty100list.csv",
    "Nifty Midcap 100": "https://www.niftyindices.com/IndexConstituent/ind_niftymidcap100list.csv",
    "Nifty Smallcap 100": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap100list.csv",
    "Nifty Smallcap 250": "https://www.niftyindices.com/IndexConstituent/ind_niftysmallcap250list.csv",
    "Nifty 500": "https://archives.nseindia.com/content/indices/ind_nifty500list.csv",
}
DEFAULT_SYMBOLS = "RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK,SBIN,SUNPHARMA,CIPLA,LT,TORNTPHARM"

st.set_page_config(page_title="NSE Signal Lab", page_icon="📈", layout="wide")
st.markdown("""
<style>
.block-container {padding-top: 1.5rem; padding-bottom: 2rem;}
[data-testid="stMetric"] {background: linear-gradient(135deg,#102a43,#163b58); padding: 16px 18px; border: 1px solid #28536e; border-radius: 14px;}
[data-testid="stMetricLabel"] {color: #c9d8e5;}
[data-testid="stMetricValue"] {color: #ffffff;}
div[data-testid="stDataFrame"] {border: 1px solid #dce5ed; border-radius: 10px; overflow: hidden;}
</style>
""", unsafe_allow_html=True)
st.title("📈 NSE Signal Lab")
st.caption("Screen index constituents, inspect rule-based candidates, and review historical trades.")

@st.cache_data(ttl=3600, show_spinner=False)
def load_constituents(index_name):
    response = requests.get(
        INDEX_URLS[index_name],
        headers={"User-Agent": "Mozilla/5.0", "Accept": "text/csv,*/*"},
        timeout=30,
    )
    response.raise_for_status()
    table = pd.read_csv(io.StringIO(response.content.decode("utf-8-sig")))
    symbol_col = next((col for col in table.columns if col.strip().lower() == "symbol"), None)
    if symbol_col is None:
        raise ValueError("The constituent file did not contain a Symbol column.")
    symbols = table[symbol_col].dropna().astype(str).str.strip().tolist()
    return [symbol for symbol in symbols if symbol and symbol.lower() != "nan"]

@st.cache_data(ttl=1800, show_spinner=False)
def get_prices(symbols, period):
    output = {}
    for symbol in symbols:
        try:
            frame = yf.download(
                f"{symbol}.NS", period=period, interval="1d", auto_adjust=False,
                progress=False, threads=False,
            )
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            required = ["Open", "High", "Low", "Close", "Volume"]
            if not frame.empty and all(column in frame.columns for column in required):
                frame = frame.dropna(subset=required).copy()
                if len(frame) >= 60:
                    output[symbol] = frame
        except Exception:
            continue
    return output

def add_indicators(frame):
    df = frame.copy()
    close = df["Close"]
    middle = close.rolling(20).mean()
    deviation = close.rolling(20).std()
    df["bb_low"] = middle - 2 * deviation
    df["bb_up"] = middle + 2 * deviation
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["macd"] = macd
    df["macd_signal"] = macd.ewm(span=9, adjust=False).mean()
    df["hist"] = df["macd"] - df["macd_signal"]
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1 / 14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    df.loc[loss.eq(0), "rsi"] = 100
    df["rsi_avg"] = df["rsi"].rolling(14).mean()
    df["vol_avg"] = df["Volume"].rolling(20).mean().shift(1)
    df["prior_high"] = df["High"].rolling(20).max().shift(1)
    df["vol_ratio"] = df["Volume"] / df["vol_avg"]
    return df

def add_signals(frame, mode):
    df = add_indicators(frame)
    green = df["Close"] > df["Open"]
    if mode == "Early":
        band_reentry = (
            (df["Close"].shift(1) < df["bb_low"].shift(1))
            & (df["Close"] > df["bb_low"])
            & (df["Close"] < df["bb_up"])
        )
        histogram_rising = (df["hist"] > df["hist"].shift(1)) & (df["hist"].shift(1) > df["hist"].shift(2))
        rsi_ok = df["rsi"].between(30, 55) & (df["rsi"] > df["rsi"].shift(1)) & (df["rsi"] > df["rsi_avg"])
        volume_ok = df["Volume"] > 1.2 * df["vol_avg"]
        df["signal"] = green & band_reentry & histogram_rising & rsi_ok & volume_ok
    else:
        macd_ok = (df["macd"] > df["macd_signal"]) & (df["macd"] > 0) & (df["hist"] > 0) & (df["hist"] > df["hist"].shift(1))
        rsi_ok = (df["rsi"] >= 60) & (df["rsi"] > df["rsi_avg"]) & (df["rsi"] > df["rsi"].shift(1))
        volume_ok = df["Volume"] > 1.5 * df["vol_avg"]
        breakout = df["Close"] >= df["prior_high"]
        df["signal"] = green & macd_ok & rsi_ok & volume_ok & breakout
    return df

def run_backtest(symbol, df, mode, cost_bps, from_date, to_date):
    trades = []
    signal_positions = np.flatnonzero(df["signal"].fillna(False).to_numpy())
    cost_fraction = cost_bps / 10_000
    for signal_pos in signal_positions:
        signal_date = df.index[signal_pos].date()
        if signal_date < from_date or signal_date > to_date:
            continue
        entry_pos = signal_pos + 1
        if entry_pos >= len(df):
            continue
        entry_price = float(df.iloc[entry_pos]["Open"])
        if not np.isfinite(entry_price) or entry_price <= 0:
            continue
        breakeven = entry_price * (1 + cost_fraction)
        exit_pos = None
        exit_price = None
        rsi_armed = False
        rsi_exit_seen = False
        exit_reason = "OPEN — waiting for RSI exit at breakeven or better"
        for pos in range(entry_pos, len(df)):
            bar = df.iloc[pos]
            current_rsi = float(bar["rsi"]) if pd.notna(bar["rsi"]) else np.nan
            prior_rsi = float(df.iloc[pos - 1]["rsi"]) if pos > entry_pos and pd.notna(df.iloc[pos - 1]["rsi"]) else np.nan
            if np.isfinite(current_rsi) and current_rsi >= 60:
                rsi_armed = True
            if rsi_armed and np.isfinite(prior_rsi) and np.isfinite(current_rsi) and prior_rsi >= 60 and current_rsi < 60:
                rsi_exit_seen = True
            close_price = float(bar["Close"])
            if rsi_exit_seen and close_price >= breakeven:
                exit_pos, exit_price = pos, close_price
                exit_reason = "RSI crossed below 60; breakeven protected"
                break
        last_pos = exit_pos if exit_pos is not None else len(df) - 1
        marked_price = exit_price if exit_price is not None else float(df.iloc[last_pos]["Close"])
        pnl_pct = (marked_price / entry_price - 1 - cost_fraction) * 100
        trades.append({
            "Stock": symbol,
            "Entry signal": f"{mode} signal",
            "Signal date": signal_date,
            "Entry date": df.index[entry_pos].date(),
            "Entry price": round(entry_price, 2),
            "Exit date": df.index[last_pos].date() if exit_pos is not None else "Open",
            "Exit price / last close": round(marked_price, 2),
            "Holding days": max(1, last_pos - entry_pos + 1),
            "Trade P/L %": round(pnl_pct, 2),
            "P/L status": "Realized" if exit_pos is not None else "Unrealized — open",
            "Exit rule/status": exit_reason,
        })
    return trades

with st.sidebar:
    st.header("Screener settings")
    if st.button("🔄 Refresh market data", use_container_width=True):
        st.cache_data.clear()
        st.rerun()
    strategy = st.selectbox("Entry strategy", ["Early", "Momentum"])
    universe = st.selectbox("Stock universe", ["Nifty 50", "Nifty 100", "Nifty Midcap 100", "Nifty Smallcap 100", "Nifty Smallcap 250", "Nifty 500", "Enter symbols"])
    period = st.selectbox("Historical prices", ["1y", "2y", "5y"], index=1)
    cost_bps = st.number_input("Estimated round-trip costs (bps)", min_value=0, max_value=500, value=20, step=5)
    if universe == "Enter symbols":
        manual_symbols = st.text_area("NSE symbols (comma or newline separated)", DEFAULT_SYMBOLS)

try:
    if universe == "Enter symbols":
        symbols = [item.strip().upper() for item in manual_symbols.replace("\n", ",").split(",") if item.strip()]
    else:
        symbols = load_constituents(universe)
except Exception as exc:
    st.error(f"Could not load {universe} constituents: {exc}")
    st.info("You can select Enter symbols as an alternative. Index membership is fetched from NSE Indices constituent files.")
    st.stop()
symbols = list(dict.fromkeys(symbols))
if not symbols:
    st.warning("No symbols found for this selection.")
    st.stop()

st.info(f"Universe: **{universe}** · {len(symbols)} symbols · Strategy: **{strategy}** · Daily price source: Yahoo Finance")
with st.spinner(f"Downloading daily prices for {len(symbols)} stocks. Larger universes may take several minutes..."):
    prices = get_prices(tuple(symbols), period)
if not prices:
    st.error("No price data was returned. Check the connection and try again later.")
    st.stop()
scored = {symbol: add_signals(frame, strategy) for symbol, frame in prices.items()}
latest_market_date = max(frame.index[-1].date() for frame in scored.values())
st.caption(f"Latest available price date: **{latest_market_date}**. Daily prices may appear after the NSE market closes and can be delayed by the data provider.")

st.subheader(f"New signals — latest available session ({strategy})")
current_rows = []
recent_rows = []
for symbol, df in scored.items():
    signal_dates = np.flatnonzero(df["signal"].fillna(False).to_numpy())
    if len(signal_dates) == 0:
        continue
    latest_signal_pos = int(signal_dates[-1])
    signal_date = df.index[latest_signal_pos].date()
    latest = df.iloc[latest_signal_pos]
    previous = df.iloc[latest_signal_pos - 1]
    row = {
        "Stock": symbol,
        "Signal date": signal_date,
        "Close": round(float(latest["Close"]), 2),
        "Change %": round((float(latest["Close"]) / float(previous["Close"]) - 1) * 100, 2),
        "RSI": round(float(latest["rsi"]), 1),
        "Volume x average": round(float(latest["vol_ratio"]), 2),
        "Signal-day low (reference)": round(float(latest["Low"]), 2),
        "Signal status": "New today" if signal_date == latest_market_date else f"Recent — {signal_date}",
    }
    if signal_date == latest_market_date:
        current_rows.append(row)
    elif latest_signal_pos >= len(df) - 6:
        recent_rows.append(row)

if current_rows:
    current_df = pd.DataFrame(current_rows).sort_values("Volume x average", ascending=False)
    st.success(f"{len(current_df)} new signal(s) on {latest_market_date}.")
    st.dataframe(current_df, use_container_width=True, hide_index=True)
    st.download_button("⬇ Download new signals CSV", current_df.to_csv(index=False).encode("utf-8"), f"{strategy.lower()}_new_signals.csv", "text/csv")
else:
    st.info(f"No new signal was found on the latest available session ({latest_market_date}). Check back after the next completed market session or use Refresh market data.")
    if recent_rows:
        st.markdown("**Recent signals from the previous five sessions**")
        recent_df = pd.DataFrame(recent_rows).sort_values(["Signal date", "Volume x average"], ascending=[False, False])
        st.dataframe(recent_df, use_container_width=True, hide_index=True)
        st.download_button("⬇ Download recent signals CSV", recent_df.to_csv(index=False).encode("utf-8"), f"{strategy.lower()}_recent_signals.csv", "text/csv")

st.subheader("Backtest trades")
st.markdown("**Entry:** next trading session open after an entry signal. **Exit:** after RSI reaches 60, exit on its cross below 60 only when the close is at or above estimated cost-adjusted breakeven. Otherwise, the trade stays open and unrealized P/L is shown.")
st.warning("No exit rule can guarantee a profit. Open trades can show negative unrealized P/L; this app does not hide losses or force profitable exits.")
with st.sidebar:
    st.subheader("Backtest range")
    earliest = min(frame.index[0].date() for frame in scored.values())
    date_range = st.date_input("Signal dates", value=(earliest, latest_market_date), min_value=earliest, max_value=latest_market_date)
if isinstance(date_range, tuple) and len(date_range) == 2:
    start_date, end_date = date_range
else:
    start_date = end_date = date_range
all_trades = []
for symbol, df in scored.items():
    all_trades.extend(run_backtest(symbol, df, strategy, cost_bps, start_date, end_date))
if all_trades:
    trades_df = pd.DataFrame(all_trades)
    realized = trades_df[trades_df["P/L status"] == "Realized"]
    open_trades = trades_df[trades_df["P/L status"] != "Realized"]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Signals / trades", len(trades_df))
    c2.metric("Realized", len(realized))
    c3.metric("Still open", len(open_trades))
    c4.metric("Average realized P/L", f"{realized['Trade P/L %'].mean():.2f}%" if not realized.empty else "—")
    st.dataframe(trades_df.sort_values(["Signal date", "Stock"], ascending=[False, True]), use_container_width=True, hide_index=True, column_config={
        "Trade P/L %": st.column_config.NumberColumn(format="%.2f%%"),
        "Entry price": st.column_config.NumberColumn(format="%.2f"),
        "Exit price / last close": st.column_config.NumberColumn(format="%.2f"),
    })
    st.download_button("⬇ Download backtest CSV", trades_df.to_csv(index=False).encode("utf-8"), f"{strategy.lower()}_backtest.csv", "text/csv")
else:
    st.info("No eligible entry signals in this date range. Try a longer history or another index universe.")
st.caption("Index membership comes from constituent files; historical prices are from Yahoo Finance. Historical results are illustrative and are not investment advice.")
