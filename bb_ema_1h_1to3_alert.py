import os
import json
import pandas as pd
import numpy as np
import ccxt
import requests

# ==========================================
# 1. कॉन्फ़िगरेशन (1h + 5 कॉइन्स + 2.5 स्पाइक फ़िल्टर + 8x + 1:3)
# ==========================================
TIMEFRAME = "1h"
EMA_FAST = 9
EMA_SLOW = 20
BB_PERIOD = 20
BB_STD = 2.0
SPIKE_WICK_RATIO = 2.5
LEVERAGE = 8
RR_T1 = 1.0
RR_T2 = 3.0  # मुख्य 1:3 लक्ष्य

SYMBOLS = [
    "DASH/USDT",
    "XLM/USDT",
    "XPL/USDT",
    "ENA/USDT",
    "CL/USDT",
]

STATE_FILE = "alerts_1h_1to3_state.json"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID")


# ==========================================
# 2. एक्सचेंज कनेक्शन (Bybit + KuCoin via ccxt)
# ==========================================
def init_exchanges() -> list[tuple[str, ccxt.Exchange]]:
    exchanges = []
    configs = [
        ("Bybit-Linear", ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "linear"}})),
        ("Bybit-Spot", ccxt.bybit({"enableRateLimit": True, "options": {"defaultType": "spot"}})),
        ("KuCoin-Spot", ccxt.kucoin({"enableRateLimit": True})),
    ]
    for label, ex in configs:
        try:
            ex.load_markets()
            exchanges.append((label, ex))
            print(f"[Connected] {label} ({len(ex.markets)} markets)")
        except Exception as exc:
            print(f"[Connection Warning] {label}: {exc}")
    return exchanges


def fetch_symbol_ohlcv(symbol: str, exchanges: list[tuple[str, ccxt.Exchange]], limit: int = 120):
    for label, ex in exchanges:
        candidates = [symbol, f"{symbol}:USDT"]
        for candidate in candidates:
            if candidate in ex.markets:
                try:
                    ohlcv = ex.fetch_ohlcv(candidate, timeframe=TIMEFRAME, limit=limit)
                    if ohlcv and len(ohlcv) >= 30:
                        return ohlcv, label
                except Exception as exc:
                    print(f"[Fetch Retry] {candidate} on {label}: {exc}")
    return None, None


# ==========================================
# 3. इंडिकेटर्स (9 EMA, 20 EMA, BB 20, 2, 0 SMA)
# ==========================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=BB_PERIOD).mean()
    df["bb_std"] = df["close"].rolling(window=BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + (BB_STD * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (BB_STD * df["bb_std"])
    return df


# ==========================================
# 4. स्पाइक फ़िल्टर (2.5), पुलबैक/ब्रेकडाउन व 1:3 सिग्नल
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
    if len(df) < 30:
        return None

    c = df.iloc[-2]
    prev = df.iloc[-3]

    if pd.isna(c["bb_upper"]) or pd.isna(c["bb_lower"]) or pd.isna(c["ema_20"]):
        return None

    # 2.5 स्पाइक फ़िल्टर
    if is_spike_candle(c, SPIKE_WICK_RATIO) or is_spike_candle(prev, SPIKE_WICK_RATIO):
        return None

    # LONG सेटअप
    long_ema_ok = (
        c["ema_9"] > c["ema_20"]
        and c["close"] > c["ema_9"]
        and c["close"] > c["ema_20"]
    )
    long_pullback_or_break = (
        prev["low"] <= prev["ema_20"] * 1.003 or c["low"] <= c["ema_9"] * 1.002
    ) and c["close"] > prev["high"] * 0.998

    if long_ema_ok and long_pullback_or_break:
        entry = float(c["close"])
        swing_low = float(df["low"].iloc[-6:-1].min())
        sl = min(swing_low * 0.998, entry - abs(entry - swing_low) - (entry * 0.001))
        if sl >= entry:
            sl = entry * 0.99

        risk = entry - sl
        if risk <= 0:
            return None

        return {
            "side": "LONG",
            "mode": "1h EMA9>20 Pullback/Breakout",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry + (risk * RR_T1),
            "t2": entry + (risk * RR_T2),
            "ema_9": float(c["ema_9"]),
            "ema_20": float(c["ema_20"]),
        }

    # SHORT सेटअप
    short_ema_ok = (
        c["ema_9"] < c["ema_20"]
        and c["close"] < c["ema_9"]
        and c["close"] < c["ema_20"]
    )
    short_pullback_or_break = (
        prev["high"] >= prev["ema_20"] * 0.997 or c["high"] >= c["ema_9"] * 0.998
    ) and c["close"] < prev["low"] * 1.002

    if short_ema_ok and short_pullback_or_break:
        entry = float(c["close"])
        swing_high = float(df["high"].iloc[-6:-1].max())
        sl = max(swing_high * 1.002, entry + abs(swing_high - entry) + (entry * 0.001))
        if sl <= entry:
            sl = entry * 1.01

        risk = sl - entry
        if risk <= 0:
            return None

        return {
            "side": "SHORT",
            "mode": "1h EMA9<20 Pullback/Breakdown",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry - (risk * RR_T1),
            "t2": entry - (risk * RR_T2),
            "ema_9": float(c["ema_9"]),
            "ema_20": float(c["ema_20"]),
        }

    return None


# ==========================================
# 5. स्टेट, फ़ॉर्मेटिंग और Telegram नोटिफिकेशन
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


def format_price(val: float) -> str:
    if val >= 1:
        return f"{val:.4f}"
    if val >= 0.01:
        return f"{val:.5f}"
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
        print(f"Telegram भेजने में त्रुटि: {exc}")


def format_alert(symbol: str, sig: dict, source_label: str) -> str:
    if sig["side"] == "LONG":
        direction_text = f"🟢 LONG ({sig['mode']})"
        trail_text = f"Close below 20 EMA ({format_price(sig['ema_20'])})"
    else:
        direction_text = f"🔴 SHORT ({sig['mode']})"
        trail_text = f"Close beyond 20 EMA ({format_price(sig['ema_20'])})"

    return (
        f"🔱🏛️ हंसराज मेघवाल 🏛️🔱\n"
        f"📊 1H BB(20,2) + 9/20 EMA TRADING ALERT 📊\n"
        f"🪙 Coin Pair: {symbol} ({source_label})\n"
        f"⏱ Timeframe: 1H | Leverage: {LEVERAGE}x\n"
        f"📈 Direction: {direction_text}\n"
        f"🕯 Candle: {sig['candle_time']}\n"
        f"📉 EMA Levels:\n"
        f"• 9 EMA: {format_price(sig['ema_9'])}\n"
        f"• 20 EMA: {format_price(sig['ema_20'])}\n"
        f"🎯 Entry Price: {format_price(sig['entry'])}\n"
        f"🛑 Stop Loss: {format_price(sig['sl'])}\n"
        f"💰 Take Profit Targets:\n"
        f"• Target 1 (1:1): {format_price(sig['t1'])}\n"
        f"• Target 2 (1:3): {format_price(sig['t2'])}\n"
        f"🔄 Trail/Exit Rule: {trail_text}"
    )


# ==========================================
# 6. मुख्य रन लूप
# ==========================================
def run_bot_once() -> None:
    exchanges = init_exchanges()
    if not exchanges:
        raise RuntimeError("Bybit या KuCoin किसी से भी कनेक्शन नहीं बन सका।")

    state = load_state()
    fetched_count = 0

    for symbol in SYMBOLS:
        try:
            ohlcv, source_label = fetch_symbol_ohlcv(symbol, exchanges)
            if not ohlcv:
                print(f"[Not Available] {symbol} (Bybit/KuCoin पर उपलब्ध नहीं)")
                continue

            fetched_count += 1
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True).dt.strftime("%Y-%m-%d %H:%M:%S")

            df = calculate_indicators(df)
            sig = evaluate_signal(df)

            if sig:
                signal_key = f"{symbol}_{sig['side']}_{sig['candle_time']}"
                if state.get(symbol) != signal_key:
                    msg = format_alert(symbol, sig, source_label)
                    send_telegram_message(msg)
                    state[symbol] = signal_key
                    save_state(state)
                    print(f"[Alert Sent] {signal_key} via {source_label}")
                else:
                    print(f"[Skip Duplicate] {signal_key}")
            else:
                print(f"[No Signal] {symbol} ({TIMEFRAME}) ({source_label})")

        except Exception as exc:
            print(f"[Error] {symbol}: {exc}")

    if fetched_count == 0:
        raise RuntimeError("किसी भी पेयर के लिए OHLCV डेटा प्राप्त नहीं हो सका।")


if __name__ == "__main__":
    print("1H BB(20,2) + 9/20 EMA (5 Coins | 2.5 Spike Filter | 8x | 1:3) Bot शुरू हो रहा है...")
    run_bot_once()
