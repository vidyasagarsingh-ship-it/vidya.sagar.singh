import io

import numpy as np
import pandas as pd
import requests
import streamlit as st
import yfinance as yf

NIFTY500_URL = "https://archives.nseindia.com/content/indices/ind_nifty500list.csv"
DEFAULT_SYMBOLS = "RELIANCE,TCS,INFY,HDFCBANK,ICICIBANK,SBIN,SUNPHARMA,CIPLA,LT,TORNTPHARM"

st.set_page_config(page_title="NSE Stock Screener", page_icon="📈", layout="wide")
st.title("📈 NSE Stock Screener")
st.caption("Rule-based screening and backtesting. This is not investment advice.")

@st.cache_data(ttl=3600)
def get_nifty500():
    response = requests.get(NIFTY500_URL, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    response.raise_for_status()
    return pd.read_csv(io.StringIO(response.text))["Symbol"].dropna().tolist()

@st.cache_data(ttl=1800, show_spinner=False)
def get_prices(symbols, period):
    output = {}
    for symbol in symbols:
        try:
            frame = yf.download(f"{symbol}.NS", period=period, interval="1d", auto_adjust=False, progress=False, threads=False)
            if isinstance(frame.columns, pd.MultiIndex):
                frame.columns = frame.columns.get_level_values(0)
            needed = ["Open", "High", "Low", "Close", "Volume"]
            if not frame.empty and all(col in frame.columns for col in needed):
                frame = frame.dropna(subset=needed)
                if len(frame) >= 60:
                    output[symbol] = frame
        except Exception:
            continue
    return output

def add_indicators(frame):
    df = frame.copy()
    close = df["Close"]
    mid = close.rolling(20).mean()
    sd = close.rolling(20).std()
    df["bb_low"], df["bb_up"] = mid - 2 * sd, mid + 2 * sd
    macd = close.ewm(span=12, adjust=False).mean() - close.ewm(span=26, adjust=False).mean()
    df["macd"] = macd
    df["signal_line"] = macd.ewm(span=9, adjust=False).mean()
    df["hist"] = df["macd"] - df["signal_line"]
    change = close.diff()
    gain = change.clip(lower=0).ewm(alpha=1/14, adjust=False).mean()
    loss = (-change.clip(upper=0)).ewm(alpha=1/14, adjust=False).mean()
    df["rsi"] = 100 - 100 / (1 + gain / loss.replace(0, np.nan))
    df.loc[loss.eq(0), "rsi"] = 100
    df["rsi_avg"] = df["rsi"].rolling(14).mean()
    df["vol_avg"] = df["Volume"].rolling(20).mean().shift(1)
    df["prior_high"] = df["High"].rolling(20).max().shift(1)
    return df

def add_signals(frame, mode):
    df = add_indicators(frame)
    green = df["Close"] > df["Open"]
    if mode == "Early":
        bb = (df["Close"].shift(1) < df["bb_low"].shift(1)) & (df["Close"] > df["bb_low"]) & (df["Close"] < df["bb_up"])
        macd_ok = (df["hist"] > df["hist"].shift(1)) & (df["hist"].shift(1) > df["hist"].shift(2))
        rsi_ok = df["rsi"].between(30, 55) & (df["rsi"] > df["rsi"].shift(1)) & (df["rsi"] > df["rsi_avg"])
        vol_ok = df["Volume"] > 1.2 * df["vol_avg"]
        df["signal"] = green & bb & macd_ok & rsi_ok & vol_ok
    else:
        macd_ok = (df["macd"] > df["signal_line"]) & (df["macd"] > 0) & (df["hist"] > 0) & (df["hist"] > df["hist"].shift(1))
        rsi_ok = (df["rsi"] >= 60) & (df["rsi"] > df["rsi_avg"]) & (df["rsi"] > df["rsi"].shift(1))
        vol_ok = df["Volume"] > 1.5 * df["vol_avg"]
        breakout = df["Close"] >= df["prior_high"]
        df["signal"] = green & macd_ok & rsi_ok & vol_ok & breakout
    df["vol_ratio"] = df["Volume"] / df["vol_avg"]
    return df

def backtest_trades(symbol, df, holding_days, cost_bps):
    results = []
    signal_positions = np.flatnonzero(df["signal"].fillna(False).to_numpy())
    for pos in signal_positions:
        entry_pos = pos + 1
        last_pos = entry_pos + holding_days - 1
        if last_pos >= len(df):
            continue
        entry = float(df.iloc[entry_pos]["Open"])
        stop = float(df.iloc[pos]["Low"])
        if not np.isfinite(entry) or entry <= 0:
            continue
        exit_pos = last_pos
        exit_price = float(df.iloc[last_pos]["Close"])
        reason = f"{holding_days}-session exit"
        for i in range(entry_pos, last_pos + 1):
            bar = df.iloc[i]
            if float(bar["Open"]) <= stop:
                exit_pos, exit_price, reason = i, float(bar["Open"]), "Stop (gap through)"
                break
            if float(bar["Low"]) <= stop:
                exit_pos, exit_price, reason = i, stop, "Stop"
                break
        ret = (exit_price / entry - 1 - cost_bps / 10000) * 100
        results.append({"Stock": symbol, "Signal date": df.index[pos].date(), "Entry date": df.index[entry_pos].date(), "Exit date": df.index[exit_pos].date(), "Entry": round(entry, 2), "Exit": round(exit_price, 2), "Exit reason": reason, "Return %": round(ret, 2)})
    return results

with st.sidebar:
    mode = st.selectbox("Strategy", ["Early", "Momentum"])
    universe = st.radio("Stock list", ["Enter symbols", "Nifty 500"])
    period = st.selectbox("History", ["1y", "2y", "5y"], index=1)
    holding_days = st.slider("Backtest holding period (trading days)", 1, 60, 10)
    cost_bps = st.number_input("Estimated trading costs (basis points)", min_value=0, max_value=500, value=20)
    if universe == "Enter symbols":
        entered = st.text_area("NSE symbols (comma separated)", DEFAULT_SYMBOLS)

try:
    symbols = get_nifty500() if universe == "Nifty 500" else [s.strip().upper() for s in entered.replace("\n", ",").split(",") if s.strip()]
except Exception as exc:
    st.error(f"Could not load the stock list: {exc}")
    st.stop()
symbols = list(dict.fromkeys(symbols))
if not symbols:
    st.warning("Enter one or more NSE symbols.")
    st.stop()

with st.spinner(f"Downloading daily prices for {len(symbols)} stocks. The Nifty 500 list may take a few minutes..."):
    prices = get_prices(tuple(symbols), period)
if not prices:
    st.error("No price data was downloaded. Check your internet connection and stock symbols, then try again.")
    st.stop()

results = {symbol: add_signals(frame, mode) for symbol, frame in prices.items()}
candidates = []
for symbol, df in results.items():
    if bool(df["signal"].iloc[-1]):
        today, prev = df.iloc[-1], df.iloc[-2]
        candidates.append({"Stock": symbol, "Date": df.index[-1].date(), "Close": round(float(today["Close"]), 2), "Change %": round((float(today["Close"]) / float(prev["Close"]) - 1) * 100, 2), "RSI": round(float(today["rsi"]), 1), "Volume x avg": round(float(today["vol_ratio"]), 2), "Stop reference (signal-day low)": round(float(today["Low"]), 2)})

st.subheader(f"Latest {mode} candidates")
if candidates:
    candidate_df = pd.DataFrame(candidates).sort_values("Volume x avg", ascending=False)
    st.dataframe(candidate_df, use_container_width=True, hide_index=True)
    st.download_button("Download candidate list (CSV)", candidate_df.to_csv(index=False).encode("utf-8"), f"nse_{mode.lower()}_candidates.csv", "text/csv")
else:
    st.info("No stocks matched the selected strategy on their latest available trading day.")

st.subheader("Historical backtest")
st.caption("Signals enter at the next session's open. The signal-day low is used as a stop. Trades are independent and overlapping trades are allowed.")
trades = []
for symbol, df in results.items():
    trades.extend(backtest_trades(symbol, df, holding_days, cost_bps))
if trades:
    trade_df = pd.DataFrame(trades)
    returns = trade_df["Return %"]
    a, b, c = st.columns(3)
    a.metric("Completed trades", len(trade_df))
    b.metric("Win rate", f"{(returns > 0).mean() * 100:.1f}%")
    c.metric("Average trade after estimated costs", f"{returns.mean():.2f}%")
    st.dataframe(trade_df.sort_values("Signal date", ascending=False), use_container_width=True, hide_index=True)
    st.download_button("Download backtest trades (CSV)", trade_df.to_csv(index=False).encode("utf-8"), f"nse_{mode.lower()}_backtest.csv", "text/csv")
else:
    st.info("No completed historical trades found. Try a longer history or a different strategy.")
