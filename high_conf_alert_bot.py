import json
import os
import time
import ccxt
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone

# ==========================================
# 1. TELEGRAM, EXCHANGE & STATE SETTINGS
# ==========================================
TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN")
    or os.getenv("BOT_TOKEN")
    or "8963851584:AAHDD47K5Q20qAURgsBIoNQhDwMfUhdyrxM"
)
TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or "6292189019"
)

EARLY_TIMEFRAME = "15m"
CONFIRM_TIMEFRAME = "1h"
MIN_SCORE_REQUIRED = 4  # 15m पर कम से कम 4/5 या 5/5 स्कोर

STATE_FILE = "high_conf_state.json"
MAX_STATE_AGE_SECONDS = 60 * 60 * 24 * 3  # 3 दिन पुराने रिकॉर्ड हटाने के लिए

# सबसे बेहतर काम करने वाले हाई-लिक्विडिटी कॉइन्स
SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "AVAX/USDT",
    "LINK/USDT",
]

# GitHub Actions पर Binance 451 ब्लॉक होने के कारण KuCoin का उपयोग
exchange = ccxt.kucoin({
    "enableRateLimit": True,
})

# ==========================================
# 2. STATE / DUPLICATE PREVENTION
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

def is_duplicate_alert(symbol: str, direction: str, candle_ts) -> bool:
    state = load_state()
    now_ts = time.time()
    cleaned = {
        k: v for k, v in state.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }
    key = f"{symbol}|{direction}|{EARLY_TIMEFRAME}|{candle_ts}"
    already_sent = key in cleaned
    if not already_sent:
        cleaned[key] = now_ts
        save_state(cleaned)
    return already_sent

# ==========================================
# 3. TECHNICAL INDICATORS CALCULATION
# ==========================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=20).mean()
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + (2 * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (2 * df["bb_std"])
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]
    df["bb_width_ma"] = df["bb_width"].rolling(window=10).mean()

    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
    avg_loss = pd.Series(loss, index=df.index).ewm(alpha=1/14, min_periods=14, adjust=False).mean()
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
# 4. 15m EARLY SCORING & 1h CONTEXT
# ==========================================
def evaluate_15m_points(df: pd.DataFrame):
    curr = df.iloc[-2]  # ताज़ा बंद 15m कैंडल
    prev = df.iloc[-3]  # उससे पिछली बंद 15m कैंडल

    long_points = []
    short_points = []

    # Point 1: Bollinger Bands Squeeze / Expansion + Midline position
    was_squeezed = prev["bb_width"] <= prev["bb_width_ma"]
    expanding = curr["bb_width"] > prev["bb_width"]
    if (was_squeezed or expanding) and curr["close"] > curr["bb_mid"]:
        long_points.append("15m BB Expansion/Breakout (Up)")
    if (was_squeezed or expanding) and curr["close"] < curr["bb_mid"]:
        short_points.append("15m BB Expansion/Breakdown (Down)")

    # Point 2: 9 & 20 EMA Alignment & Price Close
    if curr["ema9"] > curr["ema20"] and curr["close"] > curr["ema9"]:
        long_points.append("15m 9/20 EMA Bullish")
    if curr["ema9"] < curr["ema20"] and curr["close"] < curr["ema9"]:
        short_points.append("15m 9/20 EMA Bearish")

    # Point 3: Volume Spike (1.3x से अधिक)
    if curr["volume"] > (curr["vol_ma20"] * 1.3):
        if curr["close"] > curr["open"]:
            long_points.append("15m Buying Volume Spike")
        elif curr["close"] < curr["open"]:
            short_points.append("15m Selling Volume Spike")

    # Point 4: RSI Momentum Shift
    if 52 <= curr["rsi"] <= 74 and curr["rsi"] > prev["rsi"]:
        long_points.append(f"15m RSI Bullish ({curr['rsi']:.1f})")
    if 26 <= curr["rsi"] <= 48 and curr["rsi"] < prev["rsi"]:
        short_points.append(f"15m RSI Bearish ({curr['rsi']:.1f})")

    # Point 5: MACD Momentum & Histogram Expansion
    if curr["macd"] > curr["macd_signal"] and curr["macd_hist"] > prev["macd_hist"]:
        long_points.append("15m MACD Bullish")
    if curr["macd"] < curr["macd_signal"] and curr["macd_hist"] < prev["macd_hist"]:
        short_points.append("15m MACD Bearish")

    if len(long_points) >= MIN_SCORE_REQUIRED and len(long_points) > len(short_points):
        return "LONG 🟢", len(long_points), long_points, curr
    elif len(short_points) >= MIN_SCORE_REQUIRED and len(short_points) > len(long_points):
        return "SHORT 🔴", len(short_points), short_points, curr

    return None, 0, [], curr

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
def send_telegram_alert(symbol: str, direction: str, score: int, matched_list: list, candle_15m: pd.Series, h1_status: str):
    entry = float(candle_15m["close"])
    sl_pct = 0.012  # 15m अर्ली सेटअप के लिए 1.2% स्टॉप-लॉस संदर्भ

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

    reasons_text = "\n".join([f"  ✅ {item}" for item in matched_list])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    message = (
        f"🏦 <b>🔱 हंसराज मेघवाल 🔱</b>\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📊 <b>Pair:</b> {symbol} ({EARLY_TIMEFRAME} Early + {CONFIRM_TIMEFRAME} Check)\n"
        f"🎯 <b>Signal:</b> {direction}\n"
        f"⭐ <b>15m Score:</b> {score} / 5 Points\n"
        f"🧭 <b>1h Context:</b> {h1_status}\n\n"
        f"💰 <b>Entry:</b> {entry:.4f}\n"
        f"🛑 <b>Stop Loss:</b> {sl:.4f}\n"
        f"🎯 <b>TP 1:</b> {tp1:.4f}\n"
        f"🎯 <b>TP 2:</b> {tp2:.4f}\n"
        f"🎯 <b>TP 3 (1:3):</b> {tp3:.4f}\n\n"
        f"📋 <b>Matched Rules:</b>\n{reasons_text}\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"⏰ {now_str}"
    )

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML"
    }
    try:
        resp = requests.post(url, json=payload, timeout=10)
        resp.raise_for_status()
        print(f"[SENT] {symbol} ({direction} - {score}/5) | {h1_status}")
    except Exception as e:
        print(f"[ERROR] Telegram send failed for {symbol}: {e}")

# ==========================================
# 6. MAIN EXECUTION LOOP
# ==========================================
def fetch_df(symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return calculate_indicators(df)

def run_scanner():
    print(f"Starting Early {EARLY_TIMEFRAME} + {CONFIRM_TIMEFRAME} Scan...")
    for symbol in SYMBOLS:
        try:
            df_15m = fetch_df(symbol, EARLY_TIMEFRAME, limit=100)
            direction, score, matched_list, candle_15m = evaluate_15m_points(df_15m)

            if not direction:
                print(f"[SKIP] {symbol}: 15m score below {MIN_SCORE_REQUIRED}/5")
                time.sleep(0.4)
                continue

            candle_ts = candle_15m["timestamp"]
            if is_duplicate_alert(symbol, direction, candle_ts):
                print(f"[DUP_SKIP] {symbol} ({direction}) already alerted for 15m candle {candle_ts}")
                time.sleep(0.4)
                continue

            df_1h = fetch_df(symbol, CONFIRM_TIMEFRAME, limit=100)
            h1_status = get_1h_trend_status(df_1h, direction)

            send_telegram_alert(symbol, direction, score, matched_list, candle_15m, h1_status)
            time.sleep(0.5)
        except Exception as e:
            print(f"[ERROR] Failed scanning {symbol}: {e}")

if __name__ == "__main__":
    run_scanner()
