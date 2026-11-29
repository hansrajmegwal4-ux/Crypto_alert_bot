import os
import time
import ccxt
import pandas as pd
import numpy as np
import requests
from datetime import datetime, timezone

# ==========================================
# 1. TELEGRAM & EXCHANGE SETTINGS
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

TIMEFRAME = "1h"
MIN_SCORE_REQUIRED = 5  # 5 में से सभी 5 पॉइंट मैच होने पर ही अलर्ट भेजेगा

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

# Binance से डेटा लेने के लिए (यदि ब्लॉक हो तो 'kucoin' कर दें)
exchange = ccxt.binance({
    "enableRateLimit": True,
    "options": {"defaultType": "future"}
})

# ==========================================
# 2. TECHNICAL INDICATORS CALCULATION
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
# 3. 5-POINT SCORING ENGINE
# ==========================================
def evaluate_5_points(df: pd.DataFrame):
    curr = df.iloc[-2]
    prev = df.iloc[-3]

    long_points = []
    short_points = []

    was_squeezed = prev["bb_width"] <= prev["bb_width_ma"]
    expanding = curr["bb_width"] > prev["bb_width"]
    if (was_squeezed or expanding) and curr["close"] > curr["bb_mid"]:
        long_points.append("BB Expansion/Breakout (Up)")
    if (was_squeezed or expanding) and curr["close"] < curr["bb_mid"]:
        short_points.append("BB Expansion/Breakdown (Down)")

    if curr["ema9"] > curr["ema20"] and curr["close"] > curr["ema9"]:
        long_points.append("9/20 EMA Bullish Alignment")
    if curr["ema9"] < curr["ema20"] and curr["close"] < curr["ema9"]:
        short_points.append("9/20 EMA Bearish Alignment")

    if curr["volume"] > (curr["vol_ma20"] * 1.3):
        if curr["close"] > curr["open"]:
            long_points.append("Strong Buying Volume")
        elif curr["close"] < curr["open"]:
            short_points.append("Strong Selling Volume")

    if 52 <= curr["rsi"] <= 72 and curr["rsi"] > prev["rsi"]:
        long_points.append(f"RSI Bullish ({curr['rsi']:.1f})")
    if 28 <= curr["rsi"] <= 48 and curr["rsi"] < prev["rsi"]:
        short_points.append(f"RSI Bearish ({curr['rsi']:.1f})")

    if curr["macd"] > curr["macd_signal"] and curr["macd_hist"] > prev["macd_hist"]:
        long_points.append("MACD Bullish Momentum")
    if curr["macd"] < curr["macd_signal"] and curr["macd_hist"] < prev["macd_hist"]:
        short_points.append("MACD Bearish Momentum")

    if len(long_points) >= MIN_SCORE_REQUIRED and len(long_points) > len(short_points):
        return "LONG 🟢", len(long_points), long_points, curr
    elif len(short_points) >= MIN_SCORE_REQUIRED and len(short_points) > len(long_points):
        return "SHORT 🔴", len(short_points), short_points, curr

    return None, 0, [], curr

# ==========================================
# 4. TELEGRAM NOTIFICATION FORMATTER
# ==========================================
def send_telegram_alert(symbol: str, direction: str, score: int, matched_list: list, candle: pd.Series):
    entry = candle["close"]
    sl_pct = 0.015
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
        f"📊 <b>Pair:</b> {symbol} ({TIMEFRAME})\n"
        f"🎯 <b>Signal:</b> {direction}\n"
        f"⭐ <b>Confirm Score:</b> {score} / 5 Points\n\n"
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
        print(f"[SENT] Alert sent for {symbol} ({direction} - {score}/5)")
    except Exception as e:
        print(f"[ERROR] Telegram send failed for {symbol}: {e}")

# ==========================================
# 5. MAIN EXECUTION LOOP
# ==========================================
def run_scanner():
    print(f"Starting 5-Point High-Confirmation Scan ({TIMEFRAME})...")
    for symbol in SYMBOLS:
        try:
            ohlcv = exchange.fetch_ohlcv(symbol, timeframe=TIMEFRAME, limit=100)
            df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
            df = calculate_indicators(df)

            direction, score, matched_list, candle = evaluate_5_points(df)
            if direction:
                send_telegram_alert(symbol, direction, score, matched_list, candle)
            else:
                print(f"[SKIP] {symbol}: Score below {MIN_SCORE_REQUIRED}/5")

            time.sleep(0.5)
        except Exception as e:
            print(f"[ERROR] Failed scanning {symbol}: {e}")

if __name__ == "__main__":
    run_scanner()
