import json
import os
import time
from datetime import datetime, timezone

import ccxt
import numpy as np
import pandas as pd
import requests

# ==========================================
# 1. TELEGRAM, EXCHANGE, FILTERS & STATE SETTINGS
# ==========================================
TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN")
    or os.getenv("BOT_TOKEN")
    or "YOUR_TELEGRAM_BOT_TOKEN"
)
TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or "YOUR_TELEGRAM_CHAT_ID"
)

EARLY_TIMEFRAME = "1h"
CONFIRM_TIMEFRAME = "1h"
MIN_SCORE_REQUIRED = 4

RSI_LONG_MIN = 52.0
RSI_LONG_MAX = 64.0

RSI_SHORT_MIN = 36.0
RSI_SHORT_MAX = 48.0

MAX_EMA9_STRETCH_PCT = 1.0
MAX_ALERTS_PER_RUN = 3
SYMBOL_COOLDOWN_SECONDS = 3600

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE_DIR, "high_conf_state.json")
MAX_STATE_AGE_SECONDS = 60 * 60 * 24 * 3

SYMBOLS = [
    "BTC/USDT",
    "SOL/USDT",
    "BNB/USDT",
]

exchange = ccxt.kucoin({
    "enableRateLimit": True,
})


# ==========================================
# 2. STATE / DUPLICATE & COOLDOWN PREVENTION
# ==========================================
def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception as e:
        print(f"[WARN] State load failed: {e}")
        return {}


def save_state(state: dict) -> None:
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] State save failed: {e}")


def _normalize_ts_seconds(candle_ts) -> int:
    if isinstance(candle_ts, (pd.Timestamp, datetime)):
        if candle_ts.tzinfo is None:
            candle_ts = candle_ts.replace(tzinfo=timezone.utc)
        return int(candle_ts.timestamp())
    val = float(candle_ts)
    # यदि timestamp मिलीसेकंड में है (13 अंक), तो सेकंड में बदलें
    if val > 1e11:
        val = val / 1000.0
    return int(val)


def _build_keys(symbol: str, direction: str, candle_ts):
    ts_sec = _normalize_ts_seconds(candle_ts)
    hour_bucket = ts_sec // 3600
    candle_key = f"candle|{symbol}|{direction}|{EARLY_TIMEFRAME}|{hour_bucket}"
    cooldown_key = f"cooldown|{symbol}|{direction}|{EARLY_TIMEFRAME}"
    return candle_key, cooldown_key, ts_sec


def should_skip_alert(symbol: str, direction: str, candle_ts) -> bool:
    state = load_state()
    now_ts = int(time.time())

    cleaned = {
        k: v for k, v in state.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }

    candle_key, cooldown_key, _ = _build_keys(symbol, direction, candle_ts)

    if candle_key in cleaned:
        save_state(cleaned)
        return True

    last_symbol_alert_ts = cleaned.get(cooldown_key)
    if isinstance(last_symbol_alert_ts, (int, float)) and (now_ts - last_symbol_alert_ts) < SYMBOL_COOLDOWN_SECONDS:
        save_state(cleaned)
        return True

    save_state(cleaned)
    return False


def record_alert_sent(symbol: str, direction: str, candle_ts) -> None:
    state = load_state()
    now_ts = int(time.time())

    cleaned = {
        k: v for k, v in state.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }

    candle_key, cooldown_key, _ = _build_keys(symbol, direction, candle_ts)
    cleaned[candle_key] = now_ts
    cleaned[cooldown_key] = now_ts
    save_state(cleaned)


# ==========================================
# 3. TECHNICAL INDICATORS CALCULATION
# ==========================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=20).mean()
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + (2 * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (2 * df["bb_std"])
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)
    df["bb_width_ma"] = df["bb_width"].rolling(window=20).mean()

    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = pd.Series(loss, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100 - (100 / (1 + rs))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["vol_ma20"] = df["volume"].rolling(window=20).mean()

    return df


# ==========================================
# 4. SIGNAL SCORING & 1H CONTEXT
# ==========================================
def evaluate_points(df: pd.DataFrame, tf_label: str):
    if len(df) < 25:
        return None, 0, [], None, None

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    if pd.isna(curr["ema20"]) or pd.isna(curr["rsi"]) or pd.isna(curr["vol_ma20"]):
        return None, 0, [], curr, prev

    long_points = []
    short_points = []

    was_squeezed = prev["bb_width"] < prev["bb_width_ma"]
    expanding = curr["bb_width"] > prev["bb_width"]
    if (was_squeezed or expanding) and curr["close"] > curr["bb_mid"]:
        long_points.append(f"{tf_label} BB Expansion/Breakout (Up)")
    if (was_squeezed or expanding) and curr["close"] < curr["bb_mid"]:
        short_points.append(f"{tf_label} BB Expansion/Breakout (Down)")

    stretch_long_pct = ((curr["close"] - curr["ema9"]) / curr["ema9"]) * 100 if curr["ema9"] else 0
    stretch_short_pct = ((curr["ema9"] - curr["close"]) / curr["ema9"]) * 100 if curr["ema9"] else 0

    if curr["ema9"] > curr["ema20"] and curr["close"] > curr["ema9"] and stretch_long_pct <= MAX_EMA9_STRETCH_PCT:
        long_points.append(f"{tf_label} 9/20 EMA Bullish (No Over-Stretch)")
    if curr["ema9"] < curr["ema20"] and curr["close"] < curr["ema9"] and stretch_short_pct <= MAX_EMA9_STRETCH_PCT:
        short_points.append(f"{tf_label} 9/20 EMA Bearish (No Over-Stretch)")

    if curr["volume"] > (curr["vol_ma20"] * 1.3):
        if curr["close"] > curr["open"]:
            long_points.append(f"{tf_label} Buying Volume Spike")
        elif curr["close"] < curr["open"]:
            short_points.append(f"{tf_label} Selling Volume Spike")

    if RSI_LONG_MIN <= curr["rsi"] <= RSI_LONG_MAX and curr["rsi"] > prev["rsi"]:
        long_points.append(f"{tf_label} RSI Bullish ({curr['rsi']:.1f})")
    if RSI_SHORT_MIN <= curr["rsi"] <= RSI_SHORT_MAX and curr["rsi"] < prev["rsi"]:
        short_points.append(f"{tf_label} RSI Bearish ({curr['rsi']:.1f})")

    if curr["macd"] > curr["macd_signal"] and curr["macd_hist"] > prev["macd_hist"]:
        long_points.append(f"{tf_label} MACD Bullish")
    if curr["macd"] < curr["macd_signal"] and curr["macd_hist"] < prev["macd_hist"]:
        short_points.append(f"{tf_label} MACD Bearish")

    long_valid = (len(long_points) >= MIN_SCORE_REQUIRED) and (curr["rsi"] <= RSI_LONG_MAX)
    short_valid = (len(short_points) >= MIN_SCORE_REQUIRED) and (curr["rsi"] >= RSI_SHORT_MIN)

    if long_valid and len(long_points) > len(short_points):
        return "LONG 🟢", len(long_points), long_points, curr, prev
    elif short_valid and len(short_points) > len(long_points):
        return "SHORT 🔴", len(short_points), short_points, curr, prev

    return None, 0, [], curr, prev


def get_1h_trend_status(df_1h: pd.DataFrame, direction: str) -> str:
    h_curr = df_1h.iloc[-2]
    bullish_1h = (h_curr["ema9"] > h_curr["ema20"]) or (h_curr["close"] > h_curr["ema20"])
    bearish_1h = (h_curr["ema9"] < h_curr["ema20"]) or (h_curr["close"] < h_curr["ema20"])

    if "LONG" in direction:
        return "Aligned (1h Bullish ✅)" if bullish_1h else "Counter/Early (1h Not Bullish ⚠️)"
    else:
        return "Aligned (1h Bearish ✅)" if bearish_1h else "Counter/Early (1h Not Bearish ⚠️)"


# ==========================================
# 5. TELEGRAM NOTIFICATION FORMATTER
# ==========================================
def send_telegram_alert(symbol: str, direction: str, score: int, matched_list: list, h1_status: str, candle_sig) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID or "YOUR_TELEGRAM" in TELEGRAM_BOT_TOKEN:
        print("[WARN] Telegram credentials not set; skipping send.")
        return False

    entry = float(candle_sig["close"])
    sl_pct = 0.012

    if "LONG" in direction:
        sl = entry * (1 - sl_pct)
        tp1 = entry * (1 + sl_pct * 1.5)
        tp2 = entry * (1 + sl_pct * 2.5)
        tp3 = entry * (1 + sl_pct * 3.0)
    else:
        sl = entry * (1 + sl_pct)
        tp1 = entry * (1 - sl_pct * 1.5)
        tp2 = entry * (1 - sl_pct * 2.5)
        tp3 = entry * (1 - sl_pct * 3.0)

    reasons_text = "\n".join([f"✅ {item}" for item in matched_list])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    message = (
        f"<b>🏛️🔱 हंसराज मेघवाल 🔱🏛️</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Pair:</b> {symbol} ({EARLY_TIMEFRAME} Signal + {CONFIRM_TIMEFRAME} Check)\n"
        f"🎯 <b>Signal:</b> {direction}\n"
        f"⭐ <b>Score:</b> {score} / 5 Points\n"
        f"⏱️ <b>1h Context:</b> {h1_status}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"💰 <b>Entry:</b> {entry:.4f}\n"
        f"🛑 <b>Stop Loss:</b> {sl:.4f}\n"
        f"🎯 <b>TP 1:</b> {tp1:.4f}\n"
        f"🎯 <b>TP 2:</b> {tp2:.4f}\n"
        f"🎯 <b>TP 3 (1:3):</b> {tp3:.4f}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📋 <b>Matched Rules:</b>\n{reasons_text}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⏰ {now_str}"
    )

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
    }

    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        print(f"[SENT] {symbol} ({direction}) - {score}/5 | {h1_status}")
        return True
    except Exception as e:
        print(f"[ERROR] Telegram send failed for {symbol}: {e}")
        return False


# ==========================================
# 6. MAIN EXECUTION LOOP
# ==========================================
def fetch_df(symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return calculate_indicators(df)


def run_scanner():
    print(f"Starting ({EARLY_TIMEFRAME} + {CONFIRM_TIMEFRAME}) scanner...")
    candidates = []

    for symbol in SYMBOLS:
        try:
            df_sig = fetch_df(symbol, EARLY_TIMEFRAME, limit=100)
            direction, score, matched_list, candle_sig, _ = evaluate_points(df_sig, EARLY_TIMEFRAME)

            if not direction or candle_sig is None:
                print(f"[SKIP] {symbol}: No valid signal / RSI or stretch filter.")
                time.sleep(0.4)
                continue

            candle_ts = candle_sig["timestamp"]
            if should_skip_alert(symbol, direction, candle_ts):
                print(f"[SKIP_DUP_OR_COOLDOWN] {symbol} ({direction}) already alerted or in cooldown.")
                time.sleep(0.4)
                continue

            df_1h = fetch_df(symbol, CONFIRM_TIMEFRAME, limit=100)
            h1_status = get_1h_trend_status(df_1h, direction)

            rsi_distance_from_mid = abs(float(candle_sig["rsi"]) - 58.0)
            priority_key = (-score, rsi_distance_from_mid)

            candidates.append({
                "priority": priority_key,
                "symbol": symbol,
                "direction": direction,
                "score": score,
                "matched_list": matched_list,
                "h1_status": h1_status,
                "candle_ts": candle_ts,
                "candle_sig": candle_sig,
            })

            time.sleep(0.5)
        except Exception as e:
            print(f"[ERROR] Failed scanning {symbol}: {e}")

    candidates.sort(key=lambda x: x["priority"])
    selected = candidates[:MAX_ALERTS_PER_RUN]

    if len(candidates) > MAX_ALERTS_PER_RUN:
        print(f"[CAP] {len(candidates)} signals found; sending top {MAX_ALERTS_PER_RUN}.")

    for item in selected:
        sent_ok = send_telegram_alert(
            symbol=item["symbol"],
            direction=item["direction"],
            score=item["score"],
            matched_list=item["matched_list"],
            h1_status=item["h1_status"],
            candle_sig=item["candle_sig"],
        )
        if sent_ok:
            record_alert_sent(
                symbol=item["symbol"],
                direction=item["direction"],
                candle_ts=item["candle_ts"],
            )
        time.sleep(0.5)


if __name__ == "__main__":
    run_scanner()
