import csv
import hashlib
import hmac
import json
import os
import time
from datetime import datetime, timezone

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ==============================================================================
# 1. STRATEGY, COINDCX ALGO, 20 COINS & TELEGRAM CONFIGURATION
# ==============================================================================
TIMEFRAME = "1h"
EMA_FAST = 9
EMA_MID = 13
EMA_SLOW = 20
BB_PERIOD = 20
BB_STD = 2.0
SPIKE_WICK_RATIO = 2.5
MIN_BODY_RATIO = 0.45
LEVERAGE = 10
RR_T1 = 1.0
RR_T2 = 3.0

# 5 में से पूरे 5 इंडिकेटर मैच होने पर ही सिग्नल / नोटिफिकेशन
MIN_CONFLUENCE = 5
MIN_VOL_RATIO = 1.0

# CoinDCX Algo Trading Controls
ENABLE_COINDCX_ALGO = os.getenv("ENABLE_COINDCX_ALGO", "true").strip().lower() in ("1", "true", "yes")
DRY_RUN = os.getenv("DRY_RUN", "true").strip().lower() in ("1", "true", "yes")
MARGIN_PER_TRADE_USDT = float(os.getenv("MARGIN_PER_TRADE_USDT", "10.0"))

COINDCX_BASE_URL = "https://api.coindcx.com"
COINDCX_PUBLIC_CANDLES_URL = "https://public.coindcx.com/market_data/candles"
COINDCX_ORDER_CREATE_URL = f"{COINDCX_BASE_URL}/exchange/v1/derivatives/orders/create"

COINDCX_API_KEY = os.getenv("COINDCX_API_KEY", "").strip()
COINDCX_API_SECRET = os.getenv("COINDCX_API_SECRET", "").strip()

SYMBOLS = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BIGTIME/USDT",
    "ARB/USDT",
    "NEAR/USDT",
    "SUI/USDT",
    "PAXG/USDT",
    "LTC/USDT",
    "XRP/USDT",
    "BNB/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "DOGE/USDT",
    "LINK/USDT",
    "DOT/USDT",
    "TRX/USDT",
    "INJ/USDT",
    "UNI/USDT",
    "ATOM/USDT",
]

COINDCX_PAIR_MAP = {
    "BTC/USDT": "B-BTC_USDT",
    "ETH/USDT": "B-ETH_USDT",
    "SOL/USDT": "B-SOL_USDT",
    "BIGTIME/USDT": "B-BIGTIME_USDT",
    "ARB/USDT": "B-ARB_USDT",
    "NEAR/USDT": "B-NEAR_USDT",
    "SUI/USDT": "B-SUI_USDT",
    "PAXG/USDT": "B-PAXG_USDT",
    "LTC/USDT": "B-LTC_USDT",
    "XRP/USDT": "B-XRP_USDT",
    "BNB/USDT": "B-BNB_USDT",
    "ADA/USDT": "B-ADA_USDT",
    "AVAX/USDT": "B-AVAX_USDT",
    "DOGE/USDT": "B-DOGE_USDT",
    "LINK/USDT": "B-LINK_USDT",
    "DOT/USDT": "B-DOT_USDT",
    "TRX/USDT": "B-TRX_USDT",
    "INJ/USDT": "B-INJ_USDT",
    "UNI/USDT": "B-UNI_USDT",
    "ATOM/USDT": "B-ATOM_USDT",
}

STATE_FILE = os.getenv("STATE_FILE", "alerts_1h_5of5_state.json").strip()
PAPER_STATE_FILE = os.getenv("PAPER_STATE_FILE", "paper_trades_1h_1to3.json").strip()
PAPER_LOG_CSV = os.getenv("PAPER_LOG_CSV", "paper_trades_1h_1to3.csv").strip()

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID").strip()


def _to_float(val) -> float:
    if isinstance(val, pd.Series):
        val = val.iloc[-1]
    return float(val)


def get_coindcx_pair(symbol: str) -> str:
    if symbol in COINDCX_PAIR_MAP:
        return COINDCX_PAIR_MAP[symbol]
    base, quote = symbol.split("/") if "/" in symbol else (symbol, "USDT")
    return f"B-{base}_{quote}"


# ==============================================================================
# 2. COINDCX OHLCV DATA FETCHER (1H CLOSED)
# ==============================================================================
def fetch_coindcx_ohlcv(symbol: str, limit: int = 120):
    pair = get_coindcx_pair(symbol)
    fetch_limit = min(max(limit + 5, 60), 1000)

    endpoints = [
        COINDCX_PUBLIC_CANDLES_URL,
        f"{COINDCX_BASE_URL}/market_data/candles",
    ]

    for url in endpoints:
        try:
            params = {
                "pair": pair,
                "interval": TIMEFRAME,
                "limit": fetch_limit,
            }
            resp = requests.get(url, params=params, timeout=15)
            if resp.status_code != 200:
                continue

            payload = resp.json()
            rows = payload.get("data", payload) if isinstance(payload, dict) else payload
            if not isinstance(rows, list) or len(rows) < 40:
                continue

            parsed = []
            for r in rows:
                if isinstance(r, dict):
                    ts_raw = r.get("time") or r.get("ts") or r.get("start_time")
                    o_val = r.get("open")
                    h_val = r.get("high")
                    l_val = r.get("low")
                    c_val = r.get("close")
                    v_val = r.get("volume", 0.0)
                elif isinstance(r, (list, tuple)) and len(r) >= 5:
                    ts_raw, o_val, h_val, l_val, c_val = r[:5]
                    v_val = r[5] if len(r) > 5 else 0.0
                else:
                    continue

                if ts_raw is None or None in (o_val, h_val, l_val, c_val):
                    continue

                ts_ms = int(float(ts_raw))
                if ts_ms < 10**12:
                    ts_ms *= 1000

                parsed.append(
                    [
                        ts_ms,
                        float(o_val),
                        float(h_val),
                        float(l_val),
                        float(c_val),
                        float(v_val or 0.0),
                    ]
                )

            if len(parsed) < 40:
                continue

            parsed.sort(key=lambda x: x[0])
            closed_ohlcv = parsed[:-1][-limit:]
            if len(closed_ohlcv) >= 35:
                return closed_ohlcv, f"CoinDCX ({pair})"
        except Exception as exc:
            print(f"[CoinDCX Fetch Retry] {symbol} ({pair}) on {url}: {exc}")

    return None, None


# ==============================================================================
# 3. COINDCX FUTURES ORDER EXECUTION (DRY_RUN / LIVE)
# ==============================================================================
def place_coindcx_order(symbol: str, sig: dict) -> dict:
    pair = get_coindcx_pair(symbol)
    side_api = "buy" if sig["side"] == "LONG" else "sell"
    entry = float(sig["entry"])
    sl = float(sig["sl"])
    t2 = float(sig["t2"])

    notional_usdt = MARGIN_PER_TRADE_USDT * LEVERAGE
    quantity = round(notional_usdt / entry, 4) if entry > 0 else 0.0

    order_payload = {
        "timestamp": int(time.time() * 1000),
        "order": {
            "side": side_api,
            "pair": pair,
            "order_type": "market_order",
            "total_quantity": quantity,
            "leverage": LEVERAGE,
            "stop_loss_price": round(sl, 6),
            "take_profit_price": round(t2, 6),
        },
    }

    if not ENABLE_COINDCX_ALGO:
        return {"status": "DISABLED", "pair": pair, "quantity": quantity}

    if DRY_RUN:
        print(
            f"[DRY_RUN Order] {pair} | {sig['side']} | Qty={quantity} | "
            f"Lev={LEVERAGE}x | Entry={entry} | SL={sl} | T2(1:3)={t2}"
        )
        return {
            "status": "DRY_RUN",
            "pair": pair,
            "side": sig["side"],
            "quantity": quantity,
            "leverage": LEVERAGE,
            "entry": entry,
            "sl": sl,
            "t2": t2,
        }

    if not COINDCX_API_KEY or not COINDCX_API_SECRET:
        msg = "COINDCX_API_KEY या COINDCX_API_SECRET सेट नहीं है।"
        print(f"[CoinDCX Auth Error] {msg}")
        return {"status": "ERROR", "error": msg}

    try:
        json_body = json.dumps(order_payload, separators=(",", ":"))
        signature = hmac.new(
            COINDCX_API_SECRET.encode("utf-8"),
            json_body.encode("utf-8"),
            hashlib.sha256,
        ).hexdigest()

        headers = {
            "Content-Type": "application/json",
            "X-AUTH-APIKEY": COINDCX_API_KEY,
            "X-AUTH-SIGNATURE": signature,
        }

        resp = requests.post(
            COINDCX_ORDER_CREATE_URL,
            data=json_body,
            headers=headers,
            timeout=15,
        )
        resp.raise_for_status()
        res_data = resp.json()
        print(f"[CoinDCX Order Placed] {pair} ({sig['side']}): {res_data}")
        return {"status": "PLACED", "response": res_data}
    except Exception as exc:
        print(f"[CoinDCX Order Error] {pair} ({sig['side']}): {exc}")
        return {"status": "ERROR", "error": str(exc)}


# ==============================================================================
# 4. INDICATORS (3 EMA, BB, RSI, MACD, VOL, ATR)
# ==============================================================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = out[col].astype(float)

    out["ema_9"] = out["close"].ewm(span=EMA_FAST, adjust=False).mean()
    out["ema_13"] = out["close"].ewm(span=EMA_MID, adjust=False).mean()
    out["ema_20"] = out["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    out["bb_mid"] = out["close"].rolling(window=BB_PERIOD).mean()
    out["bb_std"] = out["close"].rolling(window=BB_PERIOD).std()
    out["bb_upper"] = out["bb_mid"] + (BB_STD * out["bb_std"])
    out["bb_lower"] = out["bb_mid"] - (BB_STD * out["bb_std"])
    out["bb_width"] = (out["bb_upper"] - out["bb_lower"]) / out["bb_mid"]

    delta = out["close"].diff()
    gain = delta.where(delta > 0, 0.0).ewm(alpha=1 / 14, adjust=False).mean()
    loss = (-delta.where(delta < 0, 0.0)).ewm(alpha=1 / 14, adjust=False).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))
    out["rsi"] = out["rsi"].fillna(50.0)

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["vol_ma20"] = out["volume"].rolling(window=20).mean()

    tr = pd.concat(
        [
            out["high"] - out["low"],
            (out["high"] - out["close"].shift(1)).abs(),
            (out["low"] - out["close"].shift(1)).abs(),
        ],
        axis=1,
    ).max(axis=1)
    out["atr"] = tr.rolling(window=14).mean()

    return out


# ==============================================================================
# 5. CLEAN MARKET FILTER & STRICT 5/5 CONFLUENCE
# ==============================================================================
def is_spike_candle(candle: pd.Series, max_wick_to_body_ratio: float = SPIKE_WICK_RATIO) -> bool:
    high_v = _to_float(candle["high"])
    low_v = _to_float(candle["low"])
    open_v = _to_float(candle["open"])
    close_v = _to_float(candle["close"])

    total_range = high_v - low_v
    if total_range <= 0:
        return True

    body = abs(close_v - open_v)
    upper_wick = high_v - max(open_v, close_v)
    lower_wick = min(open_v, close_v) - low_v

    min_body = max(body, close_v * 0.0015)
    body_ratio = body / total_range

    if upper_wick > max_wick_to_body_ratio * min_body or lower_wick > max_wick_to_body_ratio * min_body:
        return True
    if body_ratio < MIN_BODY_RATIO:
        return True
    return False


def is_clean_market_trade(candle: pd.Series, prev_candle: pd.Series, side: str, score: int) -> bool:
    if is_spike_candle(candle, SPIKE_WICK_RATIO):
        return False
    if score < MIN_CONFLUENCE:
        return False

    vol_ma = _to_float(candle["vol_ma20"])
    vol_v = _to_float(candle["volume"])
    if pd.isna(vol_ma) or vol_ma <= 0 or vol_v < vol_ma * MIN_VOL_RATIO:
        return False

    bb_w = _to_float(candle["bb_width"])
    prev_bb_w = _to_float(prev_candle["bb_width"])
    if pd.isna(bb_w) or pd.isna(prev_bb_w):
        return False
    if bb_w <= prev_bb_w:
        return False

    open_v = _to_float(candle["open"])
    close_v = _to_float(candle["close"])
    if side == "LONG" and not (close_v > open_v):
        return False
    if side == "SHORT" and not (close_v < open_v):
        return False

    return True


def evaluate_signal(df: pd.DataFrame) -> dict | None:
    if len(df) < 35:
        return None

    c = df.iloc[-1]
    prev = df.iloc[-2]

    required_cols = [
        "bb_upper",
        "bb_lower",
        "bb_width",
        "ema_9",
        "ema_13",
        "ema_20",
        "rsi",
        "macd",
        "macd_signal",
        "macd_hist",
        "vol_ma20",
        "atr",
    ]
    if any(pd.isna(_to_float(c[col])) for col in required_cols):
        return None

    if is_spike_candle(c, SPIKE_WICK_RATIO) or is_spike_candle(prev, SPIKE_WICK_RATIO):
        return None

    close_p = _to_float(c["close"])
    vol_p = _to_float(c["volume"])
    vol_ma = _to_float(c["vol_ma20"])
    vol_ratio = (vol_p / vol_ma) if vol_ma > 0 else 0.0

    c_bb_w = _to_float(c["bb_width"])
    prev_bb_w = _to_float(prev["bb_width"])
    min_bb_w = _to_float(df["bb_width"].iloc[-12:-1].min())

    ema9_v = _to_float(c["ema_9"])
    ema13_v = _to_float(c["ema_13"])
    ema20_v = _to_float(c["ema_20"])

    rsi_v = _to_float(c["rsi"])
    prev_rsi_v = _to_float(prev["rsi"])

    macd_v = _to_float(c["macd"])
    macd_sig_v = _to_float(c["macd_signal"])
    macd_hist_v = _to_float(c["macd_hist"])
    prev_macd_hist_v = _to_float(prev["macd_hist"])

    long_points = []
    if c_bb_w > prev_bb_w and prev_bb_w <= min_bb_w:
        long_points.append("1. BB Squeeze/Breakout UP")
    if close_p > max(ema9_v, ema13_v, ema20_v) and ema9_v > ema13_v and ema13_v > ema20_v:
        long_points.append("2. 3 EMA Bullish Close")
    if prev_rsi_v <= 50.0 and rsi_v > prev_rsi_v:
        long_points.append(f"3. RSI ({rsi_v:.1f} > 50)")
    if macd_v > macd_sig_v and macd_hist_v > prev_macd_hist_v:
        long_points.append("4. MACD Bullish Shift")
    if vol_ma > 0 and vol_p >= vol_ma * MIN_VOL_RATIO:
        long_points.append(f"5. Volume ({vol_ratio:.2f}x >= {MIN_VOL_RATIO:.2f}x)")

    short_points = []
    if c_bb_w > prev_bb_w and prev_bb_w <= min_bb_w:
        short_points.append("1. BB Squeeze/Breakout DOWN")
    if close_p < min(ema9_v, ema13_v, ema20_v) and ema9_v < ema13_v and ema13_v < ema20_v:
        short_points.append("2. 3 EMA Bearish Close")
    if prev_rsi_v >= 50.0 and rsi_v < prev_rsi_v:
        short_points.append(f"3. RSI ({rsi_v:.1f} < 50)")
    if macd_v < macd_sig_v and macd_hist_v < prev_macd_hist_v:
        short_points.append("4. MACD Bearish Shift")
    if vol_ma > 0 and vol_p >= vol_ma * MIN_VOL_RATIO:
        short_points.append(f"5. Volume ({vol_ratio:.2f}x >= {MIN_VOL_RATIO:.2f}x)")

    entry = close_p
    atr_buf = _to_float(c["atr"]) * 1.2

    if len(long_points) == 5:
        if not is_clean_market_trade(c, prev, "LONG", len(long_points)):
            return None
        swing_low = _to_float(df["low"].iloc[-6:-1].min())
        sl = min(swing_low * 0.998, entry - atr_buf)
        if sl >= entry:
            sl = entry * 0.99
        risk = entry - sl
        if risk <= 0:
            return None
        return {
            "side": "LONG",
            "mode": "5-Point Confluence (5/5)",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry + (risk * RR_T1),
            "t2": entry + (risk * RR_T2),
            "ema_9": ema9_v,
            "ema_20": ema20_v,
            "points": long_points,
        }

    if len(short_points) == 5:
        if not is_clean_market_trade(c, prev, "SHORT", len(short_points)):
            return None
        swing_high = _to_float(df["high"].iloc[-6:-1].max())
        sl = max(swing_high * 1.002, entry + atr_buf)
        if sl <= entry:
            sl = entry * 1.01
        risk = sl - entry
        if risk <= 0:
            return None
        return {
            "side": "SHORT",
            "mode": "5-Point Confluence (5/5)",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry - (risk * RR_T1),
            "t2": entry - (risk * RR_T2),
            "ema_9": ema9_v,
            "ema_20": ema20_v,
            "points": short_points,
        }

    return None


# ==============================================================================
# 6. STATE, PAPER TRADING & TELEGRAM
# ==============================================================================
def load_state() -> dict:
    if not os.path.exists(STATE_FILE):
        return {}
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_state(state: dict) -> None:
    keys = list(state.keys())[-500:]
    trimmed = {k: state[k] for k in keys}
    with open(STATE_FILE, "w", encoding="utf-8") as f:
        json.dump(trimmed, f, indent=2, ensure_ascii=False)


def load_paper_trades() -> list[dict]:
    if not os.path.exists(PAPER_STATE_FILE):
        return []
    try:
        with open(PAPER_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception:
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
    if val >= 0.01:
        return f"{val:.5f}"
    return f"{val:.7f}"


def format_card_header() -> str:
    return (
        "╔════════════════════╗\n"
        "  💰 <b>हंसराज मेघवाल</b> 💰\n"
        "╚════════════════════╝\n"
    )


def send_telegram_message(text: str) -> None:
    if "YOUR_TELEGRAM" in TELEGRAM_BOT_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print(f"[Telegram Preview]\n{text}\n{'-' * 40}")
        return

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": text,
        "parse_mode": "HTML",
        "disable_web_page_preview": True,
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
    except Exception as exc:
        print(f"[Telegram भेजने में त्रुटि]: {exc}")
        raise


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
        print(f"[Telegram Chart Preview] {title_text} | stamp={stamp_status}")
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
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.1)
        body_h = abs(c - o) if abs(c - o) > 0 else max(c * 0.0005, 1e-8)
        ax.bar(idx, body_h, bottom=min(o, c), color=color, width=0.6)

    if "ema_9" in plot_df.columns:
        ax.plot(x, plot_df["ema_9"], color="#58a6ff", label="9 EMA", linewidth=1.2)
    if "ema_20" in plot_df.columns:
        ax.plot(x, plot_df["ema_20"], color="#f79e1b", label="20 EMA", linewidth=1.2)
    if "bb_upper" in plot_df.columns and "bb_lower" in plot_df.columns:
        ax.plot(x, plot_df["bb_upper"], color="#6e7681", linestyle="--", linewidth=0.9)
        ax.plot(x, plot_df["bb_lower"], color="#6e7681", linestyle="--", linewidth=0.9)

    ax.axhline(entry, color="#38bdf8", linestyle="-.", linewidth=1.3, label=f"Entry: {format_price(entry)}")
    ax.axhline(sl, color="#ef5350", linestyle=":", linewidth=1.3, label=f"SL: {format_price(sl)}")
    ax.axhline(t1, color="#22c55e", linestyle=":", linewidth=1.3, label=f"T1: {format_price(t1)}")
    ax.axhline(t2, color="#a855f7", linestyle=":", linewidth=1.4, label=f"T2: {format_price(t2)}")

    ax.set_title(f"{symbol} ({TIMEFRAME}) | {title_text}", color="white", fontsize=11)
    ax.legend(loc="upper left", fontsize=8, framealpha=0.35)
    ax.grid(True, color="#21262d", alpha=0.5)

    if stamp_status and stamp_status.upper() in ("PASS", "FAIL"):
        is_pass = stamp_status.upper() == "PASS"
        stamp_text = "PASSED (TARGET HIT)" if is_pass else "FAILED (SL HIT)"
        stamp_color = "#4ade80" if is_pass else "#f87171"
        stamp_bg = "#052e16" if is_pass else "#450a0a"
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
            bbox=dict(boxstyle="round,pad=0.45", facecolor=stamp_bg, edgecolor=stamp_color, linewidth=1.6),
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
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024], "parse_mode": "HTML"},
                files={"photo": photo},
                timeout=25,
            )
            resp.raise_for_status()
    except Exception as exc:
        print(f"[चार्ट भेजने में त्रुटि]: {exc}")
        raise
    finally:
        if os.path.exists(chart_path):
            try:
                os.remove(chart_path)
            except Exception:
                pass


def _send_completion_alert(
    symbol: str,
    df: pd.DataFrame,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    title_text: str,
    caption: str,
    stamp_status: str | None = None,
) -> bool:
    """चार्ट और कैप्शन दोनों भेजता है और कम से कम एक सफल डिलीवरी होने पर True लौटाता है।"""
    sent_any = False
    try:
        send_telegram_chart(
            symbol=symbol,
            df=df,
            entry=entry,
            sl=sl,
            t1=t1,
            t2=t2,
            title_text=title_text,
            caption=caption,
            stamp_status=stamp_status,
        )
        sent_any = True
    except Exception as exc:
        print(f"[Completion Chart Error] {symbol}: {exc}")

    try:
        send_telegram_message(f"<b>{title_text}</b>\n\n{caption}")
        sent_any = True
    except Exception as exc:
        print(f"[Completion Msg Error] {symbol}: {exc}")

    return sent_any


def format_alert(symbol: str, sig: dict, source_label: str, algo_status: str = "") -> str:
    algo_line = f"Algo : {algo_status}\n" if algo_status else ""
    return (
        f"{format_card_header()}"
        f"5/5 ✅ | {symbol} ({sig['side']} | {LEVERAGE}x)\n"
        f"{algo_line}"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 Entry    : {format_price(sig['entry'])}\n"
        f"🎯 T1 (1:1) : {format_price(sig['t1'])}\n"
        f"🚀 T2 (1:3) : {format_price(sig['t2'])}\n"
        f"🛑 SL       : {format_price(sig['sl'])}\n"
        f"━━━━━━━━━━━━━━━━━━━━"
    )


def open_paper_trade(symbol: str, sig: dict, source_label: str, df: pd.DataFrame) -> None:
    trades = load_paper_trades()
    trade_id = f"{symbol}_{sig['side']}_{sig['candle_time']}"
    for t in trades:
        if t.get("status") == "OPEN" and t.get("trade_id") == trade_id:
            return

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
        f"{format_card_header()}"
        f"5/5 ✅ | {symbol} ({trade['side']} | {LEVERAGE}x)\n"
        f"━━━━━━━━━━━━━━━━━━━━\n"
        f"📍 Entry    : {format_price(trade['entry'])}\n"
        f"🎯 T1 (1:1) : {format_price(trade['t1'])}\n"
        f"🚀 T2 (1:3) : {format_price(trade['t2'])}\n"
        f"🛑 SL       : {format_price(trade['sl'])}\n"
        f"━━━━━━━━━━━━━━━━━━━━"
    )

    print(f"[Paper Open] {trade_id}")
    _send_completion_alert(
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
    open_trades = [x for x in trades if x.get("status") == "OPEN"]
    print(f"[PaperCheck] Open trades count: {len(open_trades)}")
    if not open_trades:
        return

    changed = False

    for t in trades:
        if t.get("status") != "OPEN":
            continue

        symbol = t.get("symbol")
        candle = latest_candles.get(symbol)
        df = latest_dfs.get(symbol)

        if (not candle or df is None) and symbol:
            ohlcv, _ = fetch_coindcx_ohlcv(symbol)
            if ohlcv:
                fetched_df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
                fetched_df["timestamp"] = pd.to_datetime(fetched_df["ts"], unit="ms", utc=True)
                fetched_df = calculate_indicators(fetched_df)
                last_c = fetched_df.iloc[-1]
                candle = {
                    "high": _to_float(last_c["high"]),
                    "low": _to_float(last_c["low"]),
                    "close": _to_float(last_c["close"]),
                }
                df = fetched_df

        if not candle or df is None:
            print(f"[PaperCheck] {symbol}: डेटा उपलब्ध नहीं है, स्किप किया गया।")
            continue

        high_p = float(candle["high"])
        low_p = float(candle["low"])
        side = t.get("side")
        entry = float(t["entry"])
        sl = float(t["sl"])
        t1 = float(t["t1"])
        t2 = float(t["t2"])
        trade_id = t.get("trade_id", symbol)

        print(f"[PaperCheck] {trade_id} ({side}) | H={high_p}, L={low_p} | Entry={entry}, T1={t1}, T2={t2}, SL={sl}")

        if side == "LONG":
            if high_p >= t2:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (LONG | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)}\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"🏁 Status   : ✅ PASSED (T2 HIT)\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 2 HIT ({trade_id})",
                    caption=caption,
                    stamp_status="PASS",
                )
                if ok:
                    t["status"] = "CLOSED"
                    t["t1_hit"] = True
                    t["exit_price"] = t2
                    t["result"] = f"TARGET 2 HIT (1:{int(RR_T2)}) - PASSED"
                    t["rr_achieved"] = f"+1:{int(RR_T2)}"
                    t["closed_at"] = datetime.now(timezone.utc).isoformat()
                    changed = True
                    append_paper_trade_csv(t)
                    save_paper_trades(trades)
                    print(f"[PaperClosed] {trade_id} -> T2 HIT (PASSED)")
                continue

            if not t.get("t1_hit") and high_p >= t1:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (LONG | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)} (HIT)\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 1 HIT ({trade_id})",
                    caption=caption,
                    stamp_status=None,
                )
                if ok:
                    t["t1_hit"] = True
                    changed = True
                    save_paper_trades(trades)
                    print(f"[PaperT1] {trade_id} -> T1 HIT")

            if low_p <= sl:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (LONG | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)}\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"🏁 Status   : ❌ FAILED (SL HIT)\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"STOP LOSS HIT ({trade_id})",
                    caption=caption,
                    stamp_status="FAIL",
                )
                if ok:
                    t["status"] = "CLOSED"
                    t["exit_price"] = sl
                    t["result"] = "STOP LOSS HIT - FAILED"
                    t["rr_achieved"] = "-1:1"
                    t["closed_at"] = datetime.now(timezone.utc).isoformat()
                    changed = True
                    append_paper_trade_csv(t)
                    save_paper_trades(trades)
                    print(f"[PaperClosed] {trade_id} -> SL HIT (FAILED)")

        elif side == "SHORT":
            if low_p <= t2:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (SHORT | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)}\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"🏁 Status   : ✅ PASSED (T2 HIT)\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 2 HIT ({trade_id})",
                    caption=caption,
                    stamp_status="PASS",
                )
                if ok:
                    t["status"] = "CLOSED"
                    t["t1_hit"] = True
                    t["exit_price"] = t2
                    t["result"] = f"TARGET 2 HIT (1:{int(RR_T2)}) - PASSED"
                    t["rr_achieved"] = f"+1:{int(RR_T2)}"
                    t["closed_at"] = datetime.now(timezone.utc).isoformat()
                    changed = True
                    append_paper_trade_csv(t)
                    save_paper_trades(trades)
                    print(f"[PaperClosed] {trade_id} -> T2 HIT (PASSED)")
                continue

            if not t.get("t1_hit") and low_p <= t1:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (SHORT | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)} (HIT)\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"TARGET 1 HIT ({trade_id})",
                    caption=caption,
                    stamp_status=None,
                )
                if ok:
                    t["t1_hit"] = True
                    changed = True
                    save_paper_trades(trades)
                    print(f"[PaperT1] {trade_id} -> T1 HIT")

            if high_p >= sl:
                caption = (
                    f"{format_card_header()}"
                    f"5/5 ✅ | {symbol} (SHORT | {LEVERAGE}x)\n"
                    f"━━━━━━━━━━━━━━━━━━━━\n"
                    f"📍 Entry    : {format_price(entry)}\n"
                    f"🎯 T1 (1:1) : {format_price(t1)}\n"
                    f"🚀 T2 (1:3) : {format_price(t2)}\n"
                    f"🏁 Status   : ❌ FAILED (SL HIT)\n"
                    f"━━━━━━━━━━━━━━━━━━━━"
                )
                ok = _send_completion_alert(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text=f"STOP LOSS HIT ({trade_id})",
                    caption=caption,
                    stamp_status="FAIL",
                )
                if ok:
                    t["status"] = "CLOSED"
                    t["exit_price"] = sl
                    t["result"] = "STOP LOSS HIT - FAILED"
                    t["rr_achieved"] = "-1:1"
                    t["closed_at"] = datetime.now(timezone.utc).isoformat()
                    changed = True
                    append_paper_trade_csv(t)
                    save_paper_trades(trades)
                    print(f"[PaperClosed] {trade_id} -> SL HIT (FAILED)")

    if changed:
        save_paper_trades(trades)


# ==============================================================================
# 7. MAIN BOT RUNNER
# ==============================================================================
def run_bot_once() -> None:
    state = load_state()
    fetched_count = 0
    latest_candles: dict[str, dict] = {}
    latest_dfs: dict[str, pd.DataFrame] = {}

    for symbol in SYMBOLS:
        try:
            ohlcv, source_label = fetch_coindcx_ohlcv(symbol)
            if not ohlcv:
                print(f"[Not Available] {symbol} के लिए CoinDCX OHLCV नहीं मिला।")
                continue

            fetched_count += 1
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = calculate_indicators(df)

            latest_closed = df.iloc[-1]
            latest_candles[symbol] = {
                "high": _to_float(latest_closed["high"]),
                "low": _to_float(latest_closed["low"]),
                "close": _to_float(latest_closed["close"]),
            }
            latest_dfs[symbol] = df

            sig = evaluate_signal(df)
            if sig:
                signal_key = f"{symbol}_{sig['side']}_{sig['candle_time']}"
                if not state.get(signal_key):
                    algo_res = place_coindcx_order(symbol, sig)
                    algo_status = algo_res.get("status", "")
                    msg = format_alert(symbol, sig, source_label or "CoinDCX", algo_status)
                    send_telegram_message(msg)
                    open_paper_trade(symbol, sig, source_label or "CoinDCX", df)
                    state[signal_key] = True
                    save_state(state)
                    print(f"[5/5 Alert Sent] {signal_key} via {source_label}")
                else:
                    print(f"[Skip Duplicate] {signal_key}")
            else:
                print(f"[No 5/5 Signal] {symbol} ({TIMEFRAME}) via {source_label}")
        except Exception as exc:
            print(f"[Error] {symbol}: {exc}")

    process_paper_trades(latest_candles, latest_dfs)
    save_state(state)

    if fetched_count == 0:
        raise RuntimeError("किसी भी कॉइन के लिए CoinDCX OHLCV डेटा प्राप्त नहीं हो सका।")


if __name__ == "__main__":
    print(f"5/5 Strict Confluence Bot ({len(SYMBOLS)} Coins | {LEVERAGE}x | 1:3 R:R | CoinDCX)")
    run_bot_once()
