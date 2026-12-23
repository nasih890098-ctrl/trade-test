"""
Shariah-screened bullish swing strategy: backtest for Rs 25,000, NSE delivery only.

Run in Google Colab (free):
    1. Upload this file
    2. !pip install yfinance
    3. !python shariah_swing_backtest.py
Outputs: a results table, trades_3Y.csv, and list_A/B/C.csv (your stock buckets).
"""
import numpy as np
import pandas as pd

BUCKETS = {
    "A": """INFY SUNPHARMA HINDUNILVR ONGC ASIANPAINT MOTHERSON BHEL ETERNAL HINDZINC MARICO
            CIPLA AMBUJACEM HAVELLS BPCL UNOMINDA BIOCON INDUSTOWER JINDALSTEL TATACONSUM TRENT""".split(),
    "B": """TCS HCLTECH DRREDDY PIDILITIND IOC HYUNDAI CGPOWER VEDL ZYDUSLIFE MAXHEALTH
            GODREJCP APOLLOTYRE PETRONET SRF LODHA VOLTAS TATATECH SAIL LAURUSLABS TMPV""".split(),
    "C": """TECHM LUPIN GAIL AUROPHARMA SONACOMS FORTIS JSL BERGEPAINT COFORGE MPHASIS
            EXIDEIND COROMANDEL UPL DALBHARAT MANKIND ASTERDM GLENMARK KPITTECH SIEMENS WELCORP""".split(),
}

CAPITAL = 25_000
SLOT = 4_000              # rupees per position
MAX_PER_BUCKET = 2        # 3 buckets x 2 = 6 positions
STOP, TARGET = 0.05, 0.10
MIN_HOLD_DAYS = 2         # calendar days, so shares are settled before selling
MAX_HOLD_DAYS = 30
SLIPPAGE = 0.001          # 0.1% each side
BROKERAGE = 0.0           # rupees per order; change to your broker's delivery fee
DP_CHARGE = 15.34         # rupees per stock sold; check your broker
PLATFORM_FEE = 1003       # Tradetron Starter+ (3 live) with GST, per month


def charges(value, side):
    exch_sebi = value * (0.0000297 + 0.000001)
    cost = value * 0.001 + exch_sebi + (exch_sebi + BROKERAGE) * 0.18 + BROKERAGE
    return cost + (value * 0.00015 if side == "buy" else DP_CHARGE)


def add_indicators(df):
    df = df.dropna().copy()
    c = df["Close"]
    d = c.diff()
    up = d.clip(lower=0).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    down = (-d.clip(upper=0)).ewm(alpha=1 / 14, adjust=False, min_periods=14).mean()
    df["rsi"] = 100 - 100 / (1 + up / down)
    df["ema20"] = c.ewm(span=20, adjust=False).mean()
    df["ema50"] = c.ewm(span=50, adjust=False).mean()
    df["sma200"] = c.rolling(200).mean()
    p = df.shift(1)       # yesterday, same as Position -1 in Tradetron
    df["setup"] = ((p.Close > p.sma200) & (p.ema20 > p.ema50) & (p.Low <= p.ema20)
                   & (p.Close > p.ema20) & (p.Close > p.Open) & p.rsi.between(45, 65))
    df["trigger"] = c > p.High
    df["trend_broken"] = p.Close < p.ema50
    return df


def market_filter(nifty):
    c = nifty["Close"].dropna()
    return (c > c.rolling(50).mean()).shift(1, fill_value=False).astype(bool)


def backtest(data, market_ok, start, end):
    cash, open_pos, trades, curve, paid = float(CAPITAL), {}, [], [], 0.0
    days = market_ok.loc[start:end].index
    bucket_of = {s: b for b, syms in BUCKETS.items() for s in syms}
    last_price = {}
    for day in days:
        # exits first, checked once a day near the close
        for sym in list(open_pos):
            if day not in data[sym].index:
                continue
            row, pos = data[sym].loc[day], open_pos[sym]
            price, held = row.Close, (day - pos["date"]).days
            last_price[sym] = price
            if held < MIN_HOLD_DAYS:
                continue
            reason = ("stop" if price <= pos["entry"] * (1 - STOP) else
                      "target" if price >= pos["entry"] * (1 + TARGET) else
                      "trend" if row.trend_broken else
                      "time" if held > MAX_HOLD_DAYS else None)
            if reason:
                value = pos["qty"] * price * (1 - SLIPPAGE)
                fee = charges(value, "sell")
                cash += value - fee
                paid += fee
                pnl = value - fee - pos["cost"]
                trades.append(dict(symbol=sym, bought=pos["date"].date(), sold=day.date(),
                                   qty=pos["qty"], buy=round(pos["entry"], 2),
                                   sell=round(price, 2), pnl=round(pnl, 2), reason=reason))
                del open_pos[sym]
        # entries
        if market_ok.loc[day]:
            for sym, bucket in bucket_of.items():
                if sym not in data or sym in open_pos or day not in data[sym].index:
                    continue
                if sum(bucket_of[s] == bucket for s in open_pos) >= MAX_PER_BUCKET:
                    continue
                row = data[sym].loc[day]
                if not (row.setup and row.trigger) or row.Close > SLOT:
                    continue
                price = row.Close * (1 + SLIPPAGE)
                qty = int(SLOT // price)
                if qty < 1:
                    continue
                fee = charges(qty * price, "buy")
                if qty * price + fee > cash:
                    continue
                cash -= qty * price + fee
                paid += fee
                open_pos[sym] = dict(date=day, qty=qty, entry=price, cost=qty * price + fee)
                last_price[sym] = row.Close
        curve.append(cash + sum(p["qty"] * last_price[s] for s, p in open_pos.items()))
    return pd.Series(curve, index=days), pd.DataFrame(trades), paid


def report(data, nifty):
    market_ok = market_filter(nifty)
    end = market_ok.index[-1]
    rows = []
    for name, months in [("1M", 1), ("6M", 6), ("1Y", 12), ("3Y", 36)]:
        start = end - pd.DateOffset(months=months)
        curve, trades, paid = backtest(data, market_ok, start, end)
        final = curve.iloc[-1]
        n = len(trades)
        bench = nifty["Close"].dropna().loc[start:end]
        rows.append({
            "Period": name,
            "Final Rs": round(final),
            "Return %": round((final / CAPITAL - 1) * 100, 1),
            "After platform fee Rs": round(final - PLATFORM_FEE * months),
            "Closed trades": n,
            "Win %": round((trades.pnl > 0).mean() * 100) if n else 0,
            "Max drawdown %": round(((curve / curve.cummax().clip(lower=CAPITAL)) - 1).min() * 100, 1),
            "Charges Rs": round(paid),
            "Nifty 50 %": round((bench.iloc[-1] / bench.iloc[0] - 1) * 100, 1),
        })
        if name == "3Y":
            trades.to_csv("trades_3Y.csv", index=False)
    return pd.DataFrame(rows), end


def download():
    import yfinance as yf
    symbols = [s for syms in BUCKETS.values() for s in syms]
    raw = yf.download([s + ".NS" for s in symbols] + ["^NSEI"], period="5y",
                      auto_adjust=True, group_by="ticker", progress=False)
    data = {}
    for s in symbols:
        df = raw[s + ".NS"][["Open", "High", "Low", "Close"]].dropna()
        if df.empty:
            print("WARNING: no data for", s, "(check the symbol)")
            continue
        jumps = df.Close.pct_change().abs()
        if (jumps > 0.30).any():
            print("CHECK:", s, "moved over 30% in a day on", jumps.idxmax().date(),
                  "(possible demerger or bad data)")
        data[s] = add_indicators(df)
    return data, raw["^NSEI"]


if __name__ == "__main__":
    for b, syms in BUCKETS.items():
        pd.DataFrame({"exchange": "NSE", "symbol": syms}).to_csv(f"list_{b}.csv", index=False)
    data, nifty = download()
    table, end = report(data, nifty)
    print("\nResults for Rs 25,000, data up to", end.date())
    print(table.to_string(index=False))
