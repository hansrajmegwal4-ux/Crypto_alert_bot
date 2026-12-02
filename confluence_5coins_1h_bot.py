import csv
import json
import os
from datetime import datetime, timezone
import ccxt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ==========================================
# 1. STRATEGY, 5 COINS & TELEGRAM CONFIG
# ==========================================
TIMEFRAME = "1h"
EMA_FAST = 9
EMA_MID = 13
EMA_SLOW = 20
BB_PERIOD = 20
BB_STD = 2.0
SPIKE_WICK_RATIO = 2.5
LEVERAGE = 10          # 10x लेवरेज
RR_T1 = 1.0            # 1:1 टारगेट
RR_T2 = 3.0            # 1:3 मुख्य टारगेट
MIN_CONFLUENCE = 4     # 5 में से कम से कम 4 पॉइंट

SYMBOLS = [
    "BZ/USDT",
    "NEAR/USDT",
    "SUI/USDT",
    "PAXG/USDT",
    "LTC/USDT",
]

STATE_FILE = "alerts_1h_1to3_state.json"
PAPER_STATE_FILE = "paper_trades_1h_1to3.json"
PAPER_LOG_CSV = "paper_trades_1h_1to3_log.csv"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID")


# ==========================================
# 2. EXCHANGE & OHLCV DATA FETCHING
# ==========================================
def init_exchanges() -> list[tuple[str, ccxt.Exchange]]:
    exchanges = []
    configs = [
        ("KuCoin-Spot", ccxt.kucoin({"enableRateLimit": True})),
        ("Binance-Spot", ccxt.binance({"enableRateLimit": True})),
    ]
    for label, ex in configs:
        try:
            ex.load_markets()
            exchanges.append((label, ex))
            print(f"[Connected] {label} ({len(ex.markets)} markets)")
        except Exception as exc:
            print(f"[Connection warning] {label}: {exc}")
    return exchanges


def fetch_symbol_ohlcv(symbol: str, exchanges: list[tuple[str, ccxt.Exchange]], limit: int = 120):
    candidates = [symbol, f"{symbol}:USDT"]
    for label, ex in exchanges:
        for candidate in candidates:
            if candidate in ex.markets:
                try:
                    ohlcv = ex.fetch_ohlcv(candidate, timeframe=TIMEFRAME, limit=limit)
                    if ohlcv and len(ohlcv) >= 40:
                        return ohlcv, label
                except Exception as exc:
                    print(f"[Fetch Retry] {candidate} on {label}: {exc}")

    # Direct KuCoin REST fallback
    try:
        kc_sym = symbol.replace("/", "-")
        url = f"https://api.kucoin.com/api/v1/market/candles?type=1hour&symbol={kc_sym}"
        res = requests.get(url, timeout=10)
        if res.status_code == 200:
            rows = res.json().get("data", [])
            if len(rows) >= 40:
                rows = rows[::-1][:limit]
                ohlcv = [
                    [
                        int(r[0]) * 1000,
                        float(r[1]),
                        float(r[3]),
                        float(r[4]),
                        float(r[2]),
                        float(r[5]),
                    ]
                    for r in rows
                ]
                return ohlcv, "KuCoin-REST"
    except Exception:
        pass

    return None, None


# ==========================================
# 3. INDICATORS (3 EMA, BB, RSI, MACD, VOL, ATR)
# ==========================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_13"] = df["close"].ewm(span=EMA_MID, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=BB_PERIOD).mean()
    df["bb_std"] = df["close"].rolling(window=BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + (BB_STD * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (BB_STD * df["bb_std"])
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)

    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["vol_ma20"] = df["volume"].rolling(window=20).mean()

    tr = pd.concat(
        [
            df["high"] - df["low"],
            (df["high"] - df["close"].shift()).abs(),
            (df["low"] - df["close"].shift()).abs(),
        ],
        axis=1,
    ).max(axis=1)
    df["atr"] = tr.rolling(window=14).mean()

    return df


# ==========================================
# 4. WICK FILTER & 5-POINT CONFLUENCE SIGNAL
# ==========================================
def is_spike_candle(candle: pd.Series, max_wick_to_body_ratio: float = SPIKE_WICK_RATIO) -> bool:
    total_range = float(candle["high"]) - float(candle["low"])
    if total_range <= 0:
        return True

    body = abs(float(candle["close"]) - float(candle["open"]))
    upper_wick = float(candle["high"]) - max(float(candle["open"]), float(candle["close"]))
    lower_wick = min(float(candle["open"]), float(candle["close"])) - float(candle["low"])

    min_body = max(body, float(candle["close"]) * 0.0015)
    if upper_wick > max_wick_to_body_ratio * min_body or lower_wick > max_wick_to_body_ratio * min_body:
        return True
    return False


def evaluate_signal(df: pd.DataFrame) -> dict | None:
    if len(df) < 35:
        return None

    c = df.iloc[-2]
    prev = df.iloc[-3]
    recent_bb_min = df["bb_width"].iloc[-12:-2].min()

    if pd.isna(c["bb_upper"]) or pd.isna(c["bb_lower"]) or pd.isna(c["ema_20"]) or pd.isna(c["atr"]):
        return None

    if is_spike_candle(c, SPIKE_WICK_RATIO) or is_spike_candle(prev, SPIKE_WICK_RATIO):
        return None

    # --- LONG 5-POINT CONFLUENCE ---
    long_points = []
    if (c["bb_width"] > prev["bb_width"]) and (prev["bb_width"] <= recent_bb_min * 1.35) and (c["close"] > c["bb_mid"]):
        long_points.append("1. BB Squeeze/Breakout UP")
    if float(c["close"]) > max(float(c["ema_9"]), float(c["ema_13"]), float(c["ema_20"])) and float(c["close"]) > float(c["open"]):
        long_points.append("2. 3 EMA Bullish Close")
    if float(c["rsi"]) > 50.0 and float(c["rsi"]) >= float(prev["rsi"]):
        long_points.append(f"3. RSI {float(c['rsi']):.1f} (>50)")
    if float(c["macd"]) > float(c["macd_signal"]) or float(c["macd_hist"]) > float(prev["macd_hist"]):
        long_points.append("4. MACD Bullish Shift")
    if float(c["vol_ma20"]) > 0 and float(c["volume"]) >= float(c["vol_ma20"]) * 1.3:
        long_points.append(f"5. Volume {float(c['volume'])/float(c['vol_ma20']):.1f}x")

    # --- SHORT 5-POINT CONFLUENCE ---
    short_points = []
    if (c["bb_width"] > prev["bb_width"]) and (prev["bb_width"] <= recent_bb_min * 1.35) and (c["close"] < c["bb_mid"]):
        short_points.append("1. BB Squeeze/Breakdown DOWN")
    if float(c["close"]) < min(float(c["ema_9"]), float(c["ema_13"]), float(c["ema_20"])) and float(c["close"]) < float(c["open"]):
        short_points.append("2. 3 EMA Bearish Close")
    if float(c["rsi"]) < 50.0 and float(c["rsi"]) <= float(prev["rsi"]):
        short_points.append(f"3. RSI {float(c['rsi']):.1f} (<50)")
    if float(c["macd"]) < float(c["macd_signal"]) or float(c["macd_hist"]) < float(prev["macd_hist"]):
        short_points.append("4. MACD Bearish Shift")
    if float(c["vol_ma20"]) > 0 and float(c["volume"]) >= float(c["vol_ma20"]) * 1.3:
        short_points.append(f"5. Volume {float(c['volume'])/float(c['vol_ma20']):.1f}x")

    entry = float(c["close"])
    atr_buf = float(c["atr"]) * 1.2

    if len(long_points) >= MIN_CONFLUENCE and len(long_points) > len(short_points):
        swing_low = float(df["low"].iloc[-6:-1].min())
        sl = min(swing_low * 0.996, entry - atr_buf)
        if sl >= entry:
            sl = entry * 0.99
        risk = entry - sl
        if risk <= 0:
            return None
        return {
            "side": "LONG",
            "mode": f"1h 5-Point Confluence ({len(long_points)}/5)",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry + (risk * RR_T1),
            "t2": entry + (risk * RR_T2),
            "ema_9": float(c["ema_9"]),
            "ema_20": float(c["ema_20"]),
            "points": long_points,
        }

    if len(short_points) >= MIN_CONFLUENCE and len(short_points) > len(long_points):
        swing_high = float(df["high"].iloc[-6:-1].max())
        sl = max(swing_high * 1.004, entry + atr_buf)
        if sl <= entry:
            sl = entry * 1.01
        risk = sl - entry
        if risk <= 0:
            return None
        return {
            "side": "SHORT",
            "mode": f"1h 5-Point Confluence ({len(short_points)}/5)",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry - (risk * RR_T1),
            "t2": entry - (risk * RR_T2),
            "ema_9": float(c["ema_9"]),
            "ema_20": float(c["ema_20"]),
            "points": short_points,
        }

    return None


# ==========================================
# 5. STATE, PAPER TRADING PERSISTENCE & TELEGRAM
# ==========================================
def load_state() -> dict:
    if os.path.exists(STATE_FILE):
        try:
            with open(STATE_FILE, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return {}
    return {}


def save_state(state: dict) -> None:
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)


def load_paper_trades() -> list[dict]:
    if os.path.exists(PAPER_STATE_FILE):
        try:
            with open(PAPER_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
    return []


def save_paper_trades(trades: list[dict]) -> None:
    with open(PAPER_STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(trades, f, indent=2, ensure_ascii=False)


def append_paper_trade_csv(trade: dict) -> None:
    file_exists = os.path.exists(PAPER_LOG_CSV)
    fieldnames = [
        "trade_id",
        "symbol",
        "side",
        "leverage",
        "entry",
        "sl",
        "t1",
        "t2",
        "exit_price",
        "result",
        "rr_achieved",
        "opened_at",
        "closed_at",
    ]
    with open(PAPER_LOG_CSV, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: trade.get(k, "") for k in fieldnames})


def format_price(val: float) -> str:
    if val >= 10:
        return f"{val:.4f}"
    if val >= 0.05:
        return f"{val:.4f}"
    return f"{val:.6f}"


def send_telegram_message(text: str) -> None:
    if "YOUR_TELEGRAM" in TELEGRAM_BOT_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print(f"[Telegram Preview]\n{text}\n{'-' * 40}")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
    except Exception as exc:
        print(f"Telegram मैसेज भेजने में त्रुटि: {exc}")


def send_telegram_chart(
    symbol: str,
    df: pd.DataFrame,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    title_text: str,
    caption: str,
    stamp_status: str | None = None,
) -> None:
    if "YOUR_TELEGRAM" in TELEGRAM_BOT_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print(f"[Telegram Chart Preview] {title_text} | Stamp={stamp_status}\n{caption}\n{'-' * 40}")
        return

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    plot_df = df.tail(30).reset_index(drop=True)
    x = range(len(plot_df))

    for idx, row in plot_df.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = "#26a69a" if c >= o else "#ef5350"
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.2)
        body_h = abs(c - o) if abs(c - o) > 0 else max(c * 0.0005, 1e-6)
        ax.bar(idx, body_h, bottom=min(o, c), color=color, width=0.6)

    if "ema_9" in plot_df.columns:
        ax.plot(x, plot_df["ema_9"], color="#00e5ff", label="9 EMA", linewidth=1.3)
    if "ema_20" in plot_df.columns:
        ax.plot(x, plot_df["ema_20"], color="#ffab00", label="20 EMA", linewidth=1.3)
    if "bb_upper" in plot_df.columns and "bb_lower" in plot_df.columns:
        ax.plot(x, plot_df["bb_upper"], color="#64b5f6", linestyle="--", linewidth=1.0)
        ax.plot(x, plot_df["bb_lower"], color="#64b5f6", linestyle="--", linewidth=1.0)

    ax.axhline(y=entry, color="#2196f3", linestyle="-", linewidth=1.3, label=f"Entry: {format_price(entry)}")
    ax.axhline(y=sl, color="#ef5350", linestyle="--", linewidth=1.3, label=f"SL: {format_price(sl)}")
    ax.axhline(y=t1, color="#00e676", linestyle=":", linewidth=1.3, label=f"T1 (1:1): {format_price(t1)}")
    ax.axhline(y=t2, color="#ffd54f", linestyle="-.", linewidth=1.4, label=f"T2 (1:3): {format_price(t2)}")

    ax.set_title(f"हंसराज मेघवाल | {symbol} ({TIMEFRAME})\n{title_text}", fontsize=11, fontweight="bold", color="#ffffff", pad=10)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.85)
    ax.grid(True, color="#21262d", linestyle=":", alpha=0.6)

    if stamp_status and stamp_status.upper() in ("PASS", "FAIL"):
        is_pass = stamp_status.upper() == "PASS"
        stamp_text = "PASSED ✓ (1:3 TARGET HIT)" if is_pass else "FAILED ✗ (STOP LOSS HIT)"
        stamp_color = "#00e676" if is_pass else "#ff5252"
        stamp_bg = "#062e1b" if is_pass else "#3b0a0a"
        ax.text(
            0.64,
            0.82,
            stamp_text,
            transform=ax.transAxes,
            fontsize=11,
            fontweight="bold",
            color=stamp_color,
            ha="center",
            va="center",
            rotation=10,
            bbox=dict(boxstyle="round,pad=0.45", facecolor=stamp_bg, edgecolor=stamp_color, linewidth=2.0, alpha=0.92),
            zorder=20,
        )

    plt.tight_layout()
    chart_path = f"chart_{symbol.replace('/', '_')}.png"
    plt.savefig(chart_path, facecolor="#0d1117", edgecolor="none")
    plt.close(fig)

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(chart_path, "rb") as photo:
            resp = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024]},
                files={"photo": photo},
                timeout=25,
            )
            resp.raise_for_status()
    except Exception as exc:
        print(f"चार्ट भेजने में त्रुटि: {exc}")
    finally:
        if os.path.exists(chart_path):
            try:
                os.remove(chart_path)
            except Exception:
                pass


def format_alert(symbol: str, sig: dict, source_label: str) -> str:
    direction_text = f"🟢 LONG ({sig['mode']})" if sig["side"] == "LONG" else f"🔴 SHORT ({sig['mode']})"
    rules_txt = "\n".join(f"  • {p}" for p in sig.get("points", []))
    return (
        "🔔 हंसराज मेघवाल 🔔\n"
        "📊 1H 5-POINT CONFLUENCE + BB/EMA ALERT\n"
        f"🪙 Coin Pair: {symbol} ({source_label})\n"
        f"⏱ Timeframe: {TIMEFRAME} | Leverage: {LEVERAGE}x | R:R: 1:{int(RR_T2)}\n"
        f"📍 Direction: {direction_text}\n"
        f"🕒 Candle: {sig['candle_time']}\n"
        "📈 Indicator Levels:\n"
        f"  • 9 EMA: {format_price(sig['ema_9'])}\n"
        f"  • 20 EMA: {format_price(sig['ema_20'])}\n"
        f"{rules_txt}\n"
        f"🎯 Entry Price: {format_price(sig['entry'])}\n"
        f"🛑 Stop Loss: {format_price(sig['sl'])}\n"
        f"🥇 Target 1 (1:1): {format_price(sig['t1'])}\n"
        f"🏆 Target 2 (1:3): {format_price(sig['t2'])}"
    )


def open_paper_trade(symbol: str, sig: dict, source_label: str, df: pd.DataFrame) -> None:
    trades = load_paper_trades()
    for t in trades:
        if t.get("status") == "OPEN" and t.get("symbol") == symbol and t.get("side") == sig["side"]:
            return

    trade_id = f"{symbol}_{sig['side']}_{sig['candle_time']}"
    trade = {
        "trade_id": trade_id,
        "symbol": symbol,
        "side": sig["side"],
        "leverage": LEVERAGE,
        "entry": float(sig["entry"]),
        "sl": float(sig["sl"]),
        "t1": float(sig["t1"]),
        "t2": float(sig["t2"]),
        "t1_hit": False,
        "status": "OPEN",
        "opened_at": datetime.now(timezone.utc).isoformat(),
    }
    trades.append(trade)
    save_paper_trades(trades)

    caption = (
        "🔔 हंसराज मेघवाल 🔔\n"
        f"📝 PAPER TRADE OPENED ({LEVERAGE}x | 1:{int(RR_T2)} R:R)\n"
        f"🪙 Pair: {symbol} ({source_label}) | Side: {trade['side']}\n"
        f"🎯 Entry: {format_price(trade['entry'])}\n"
        f"🛑 SL: {format_price(trade['sl'])}\n"
        f"🥇 T1 (1:1): {format_price(trade['t1'])}\n"
        f"🏆 T2 (1:3): {format_price(trade['t2'])}"
    )
    print(f"[Paper Open] {trade_id}")
    send_telegram_chart(
        symbol=symbol,
        df=df,
        entry=trade["entry"],
        sl=trade["sl"],
        t1=trade["t1"],
        t2=trade["t2"],
        title_text=f"PAPER TRADE OPENED ({trade_id})",
        caption=caption,
        stamp_status=None,
    )


def process_paper_trades(latest_candles: dict[str, dict], latest_dfs: dict[str, pd.DataFrame]) -> None:
    trades = load_paper_trades()
    changed = False

    for t in trades:
        if t.get("status") != "OPEN":
            continue

        symbol = t.get("symbol")
        candle = latest_candles.get(symbol)
        df = latest_dfs.get(symbol)
        if not candle or df is None:
            continue

        high_p = float(candle["high"])
        low_p = float(candle["low"])
        side = t.get("side")
        entry = float(t["entry"])
        sl = float(t["sl"])
        t1 = float(t["t1"])
        t2 = float(t["t2"])

        if side == "LONG":
            if high_p >= t2:
                t["status"] = "CLOSED"
                t["exit_price"] = t2
                t["result"] = f"TARGET 2 HIT (1:{int(RR_T2)}) - PASSED"
                t["rr_achieved"] = f"+1:{int(RR_T2)}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    f"🏆 PAPER TRADE COMPLETED - TARGET 2 (1:{int(RR_T2)}) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} -> Exit: {format_price(t2)}\n"
                    f"📈 Result: +1:{int(RR_T2)} Target Completed | Status: PASSED"
                )
                print(f"[Paper Closed - T2 PASS] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 2 (1:{int(RR_T2)}) HIT - LONG",
                    caption=caption,
                    stamp_status="PASS",
                )
                continue

            if not t.get("t1_hit") and high_p >= t1:
                t["t1_hit"] = True
                changed = True
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    "🥇 PAPER TRADE UPDATE - TARGET 1 (1:1) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} | T1: {format_price(t1)}\n"
                    f"🏆 Next T2 (1:{int(RR_T2)}): {format_price(t2)} | SL: {format_price(sl)}"
                )
                print(f"[Paper T1 Hit] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 1 (1:1) HIT - LONG",
                    caption=caption,
                    stamp_status=None,
                )

            if low_p <= sl:
                t["status"] = "CLOSED"
                t["exit_price"] = sl
                t["result"] = "STOP LOSS HIT - FAILED"
                t["rr_achieved"] = f"-1:{int(RR_T1)}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    "🛑 PAPER TRADE COMPLETED - STOP LOSS HIT ❌\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} -> Exit: {format_price(sl)}\n"
                    "📉 Result: Stop Loss Hit | Status: FAILED"
                )
                print(f"[Paper Closed - SL FAIL] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="STOP LOSS HIT - LONG",
                    caption=caption,
                    stamp_status="FAIL",
                )

        elif side == "SHORT":
            if low_p <= t2:
                t["status"] = "CLOSED"
                t["exit_price"] = t2
                t["result"] = f"TARGET 2 HIT (1:{int(RR_T2)}) - PASSED"
                t["rr_achieved"] = f"+1:{int(RR_T2)}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    f"🏆 PAPER TRADE COMPLETED - TARGET 2 (1:{int(RR_T2)}) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} -> Exit: {format_price(t2)}\n"
                    f"📈 Result: +1:{int(RR_T2)} Target Completed | Status: PASSED"
                )
                print(f"[Paper Closed - T2 PASS] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 2 (1:{int(RR_T2)}) HIT - SHORT",
                    caption=caption,
                    stamp_status="PASS",
                )
                continue

            if not t.get("t1_hit") and low_p <= t1:
                t["t1_hit"] = True
                changed = True
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    "🥇 PAPER TRADE UPDATE - TARGET 1 (1:1) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} | T1: {format_price(t1)}\n"
                    f"🏆 Next T2 (1:{int(RR_T2)}): {format_price(t2)} | SL: {format_price(sl)}"
                )
                print(f"[Paper T1 Hit] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 1 (1:1) HIT - SHORT",
                    caption=caption,
                    stamp_status=None,
                )

            if high_p >= sl:
                t["status"] = "CLOSED"
                t["exit_price"] = sl
                t["result"] = "STOP LOSS HIT - FAILED"
                t["rr_achieved"] = f"-1:{int(RR_T1)}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    "🔔 हंसराज मेघवाल 🔔\n"
                    "🛑 PAPER TRADE COMPLETED - STOP LOSS HIT ❌\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} -> Exit: {format_price(sl)}\n"
                    "📉 Result: Stop Loss Hit | Status: FAILED"
                )
                print(f"[Paper Closed - SL FAIL] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="STOP LOSS HIT - SHORT",
                    caption=caption,
                    stamp_status="FAIL",
                )

    if changed:
        save_paper_trades(trades)


# ==========================================
# 6. MAIN BOT RUNNER
# ==========================================
def run_bot_once() -> None:
    exchanges = init_exchanges()
    if not exchanges:
        raise RuntimeError("Exchange से कनेक्शन नहीं बन सका।")

    state = load_state()
    fetched_count = 0
    latest_candles: dict[str, dict] = {}
    latest_dfs: dict[str, pd.DataFrame] = {}

    for symbol in SYMBOLS:
        try:
            ohlcv, source_label = fetch_symbol_ohlcv(symbol, exchanges, limit=120)
            if not ohlcv:
                print(f"[Not Available] {symbol} के लिए OHLCV डेटा उपलब्ध नहीं।")
                continue

            fetched_count += 1
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = calculate_indicators(df)

            latest_closed = df.iloc[-2]
            latest_candles[symbol] = {
                "high": float(latest_closed["high"]),
                "low": float(latest_closed["low"]),
                "close": float(latest_closed["close"]),
            }
            latest_dfs[symbol] = df

            sig = evaluate_signal(df)
            if sig:
                signal_key = f"{symbol}_{sig['side']}_{sig['candle_time']}"
                if state.get(symbol) != signal_key:
                    msg = format_alert(symbol, sig, source_label)
                    send_telegram_message(msg)
                    open_paper_trade(symbol, sig, source_label, df)
                    state[symbol] = signal_key
                    save_state(state)
                    print(f"[Alert Sent] {signal_key} via {source_label}")
                else:
                    print(f"[Skip Duplicate] {signal_key}")
            else:
                print(f"[No Signal] {symbol} ({TIMEFRAME}) ({source_label})")

        except Exception as exc:
            print(f"[Error] {symbol}: {exc}")

    process_paper_trades(latest_candles, latest_dfs)

    if fetched_count == 0:
        raise RuntimeError("किसी भी पेयर के लिए OHLCV डेटा प्राप्त नहीं हो सका।")


if __name__ == "__main__":
    print(f"1H 5-Point Confluence + BB/EMA Bot | {LEVERAGE}x | 1:{int(RR_T2)} R:R | Coins: {', '.join(SYMBOLS)}")
    run_bot_once()
