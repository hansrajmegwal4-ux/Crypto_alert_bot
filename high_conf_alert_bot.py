import csv
import json
import os
import time
from datetime import datetime, timezone
import ccxt
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ==============================================================================
# 1. TELEGRAM, EXCHANGE, FILTERS & PAPER TRADE SETTINGS
# ==============================================================================
TRADER_NAME = "हंसराज मेघवाल"
STRATEGY_NAME = "HIGH_CONF_ALERT"
HEADER_NAME = f"🔱 {TRADER_NAME} 🔱"

TELEGRAM_BOT_TOKEN = (
    os.getenv("TELEGRAM_BOT_TOKEN")
    or os.getenv("BOT_TOKEN")
    or ""
).strip()
TELEGRAM_CHAT_ID = (
    os.getenv("TELEGRAM_CHAT_ID")
    or os.getenv("CHAT_ID")
    or ""
).strip()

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

LEVERAGE = 10.0
INITIAL_BALANCE = 1000.0
MARGIN_PER_TRADE = 100.0
FEE_RATE = 0.0005

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATE_FILE = os.path.join(BASE_DIR, "high_conf_state.json")
LOG_CSV_FILE = os.path.join(BASE_DIR, "high_conf_trades_log.csv")
MAX_STATE_AGE_SECONDS = 60 * 60 * 24 * 3

SYMBOLS = [
    "BTC/USDT",
    "SOL/USDT",
    "BNB/USDT",
]

exchange = ccxt.kucoin(
    {
        "enableRateLimit": True,
    }
)


# ==============================================================================
# 2. STATE / DUPLICATE, COOLDOWN & PAPER TRADE LOG
# ==============================================================================
def load_state() -> dict:
    default_state = {
        "alerts": {},
        "balance": INITIAL_BALANCE,
        "open_positions": {},
    }
    if not os.path.exists(STATE_FILE):
        return default_state
    try:
        with open(STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return default_state
        if "alerts" not in data:
            alerts_only = {
                k: v
                for k, v in data.items()
                if k not in ("alerts", "balance", "open_positions")
            }
            data = {
                "alerts": alerts_only,
                "balance": float(data.get("balance", INITIAL_BALANCE)),
                "open_positions": data.get("open_positions", {}),
            }
        data.setdefault("alerts", {})
        data.setdefault("balance", INITIAL_BALANCE)
        data.setdefault("open_positions", {})
        return data
    except Exception as e:
        print(f"[WARN] State load failed: {e}")
        return default_state


def save_state(state: dict) -> None:
    try:
        os.makedirs(os.path.dirname(STATE_FILE) or ".", exist_ok=True)
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[WARN] State save failed: {e}")


def append_trade_log(row: dict) -> None:
    file_exists = os.path.exists(LOG_CSV_FILE)
    fieldnames = [
        "closed_at_utc",
        "strategy",
        "symbol",
        "side",
        "entry_price",
        "stop_loss",
        "target_1",
        "target_2",
        "target_3",
        "exit_price",
        "exit_reason",
        "margin_usd",
        "leverage",
        "gross_pnl_usd",
        "fee_usd",
        "net_pnl_usd",
        "balance_after_usd",
    ]
    os.makedirs(os.path.dirname(LOG_CSV_FILE) or ".", exist_ok=True)
    with open(LOG_CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def _normalize_ts_seconds(candle_ts) -> int:
    if isinstance(candle_ts, (pd.Timestamp, datetime)):
        if candle_ts.tzinfo is None:
            candle_ts = candle_ts.replace(tzinfo=timezone.utc)
        return int(candle_ts.timestamp())
    val = float(candle_ts)
    if val > 1e11:
        val = val / 1000.0
    return int(val)


def _build_keys(symbol: str, direction: str, candle_ts) -> tuple[str, str, int]:
    ts_sec = _normalize_ts_seconds(candle_ts)
    hour_bucket = ts_sec // 3600
    candle_key = f"candle|{symbol}|{direction}|{EARLY_TIMEFRAME}|{hour_bucket}"
    cooldown_key = f"cooldown|{symbol}|{direction}|{EARLY_TIMEFRAME}"
    return candle_key, cooldown_key, ts_sec


def should_skip_alert(symbol: str, direction: str, candle_ts) -> bool:
    state = load_state()
    now_ts = int(time.time())
    alerts = state.setdefault("alerts", {})
    cleaned = {
        k: v
        for k, v in alerts.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }
    state["alerts"] = cleaned

    candle_key, cooldown_key, _ = _build_keys(symbol, direction, candle_ts)
    if candle_key in cleaned:
        save_state(state)
        return True

    last_symbol_alert_ts = cleaned.get(cooldown_key)
    if isinstance(last_symbol_alert_ts, (int, float)) and (
        now_ts - last_symbol_alert_ts
    ) < SYMBOL_COOLDOWN_SECONDS:
        save_state(state)
        return True

    save_state(state)
    return False


def record_alert_sent(symbol: str, direction: str, candle_ts) -> None:
    state = load_state()
    now_ts = int(time.time())
    alerts = state.setdefault("alerts", {})
    cleaned = {
        k: v
        for k, v in alerts.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }
    candle_key, cooldown_key, _ = _build_keys(symbol, direction, candle_ts)
    cleaned[candle_key] = now_ts
    cleaned[cooldown_key] = now_ts
    state["alerts"] = cleaned
    save_state(state)


# ==============================================================================
# 3. TECHNICAL INDICATORS & SIGNAL SCORING
# ==============================================================================
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["ema9"] = df["close"].ewm(span=9, adjust=False).mean()
    df["ema20"] = df["close"].ewm(span=20, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=20).mean()
    df["bb_std"] = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + (2.0 * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (2.0 * df["bb_std"])
    df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)
    df["bb_width_ma"] = df["bb_width"].rolling(window=20).mean()

    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = pd.Series(loss, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    ema12 = df["close"].ewm(span=12, adjust=False).mean()
    ema26 = df["close"].ewm(span=26, adjust=False).mean()
    df["macd"] = ema12 - ema26
    df["macd_signal"] = df["macd"].ewm(span=9, adjust=False).mean()
    df["macd_hist"] = df["macd"] - df["macd_signal"]

    df["vol_ma20"] = df["volume"].rolling(window=20).mean()
    return df


def evaluate_points(df: pd.DataFrame, tf_label: str):
    if len(df) < 25:
        return None, 0, [], None, None

    curr = df.iloc[-2]
    prev = df.iloc[-3]

    if pd.isna(curr["ema20"]) or pd.isna(curr["rsi"]) or pd.isna(curr["bb_mid"]):
        return None, 0, [], curr, prev

    long_points = []
    short_points = []

    was_squeezed = bool(prev["bb_width"] < prev["bb_width_ma"]) if pd.notna(prev["bb_width"]) and pd.notna(prev["bb_width_ma"]) else False
    expanding = bool(curr["bb_width"] > prev["bb_width"]) if pd.notna(curr["bb_width"]) and pd.notna(prev["bb_width"]) else False

    if (was_squeezed or expanding) and curr["close"] > curr["bb_mid"]:
        long_points.append(f"{tf_label} BB Expansion/Breakout (Up)")
    if (was_squeezed or expanding) and curr["close"] < curr["bb_mid"]:
        short_points.append(f"{tf_label} BB Expansion/Breakout (Down)")

    stretch_long_pct = ((curr["close"] - curr["ema9"]) / curr["ema9"]) * 100.0 if curr["ema9"] else 999.0
    stretch_short_pct = ((curr["ema9"] - curr["close"]) / curr["ema9"]) * 100.0 if curr["ema9"] else 999.0

    if curr["ema9"] > curr["ema20"] and curr["close"] > curr["ema9"] and stretch_long_pct <= MAX_EMA9_STRETCH_PCT:
        long_points.append(f"{tf_label} 9/20 EMA Bullish (No Over-Stretch)")
    if curr["ema9"] < curr["ema20"] and curr["close"] < curr["ema9"] and stretch_short_pct <= MAX_EMA9_STRETCH_PCT:
        short_points.append(f"{tf_label} 9/20 EMA Bearish (No Over-Stretch)")

    if pd.notna(curr["vol_ma20"]) and curr["vol_ma20"] > 0 and curr["volume"] > curr["vol_ma20"] * 1.3:
        if curr["close"] > curr["open"]:
            long_points.append(f"{tf_label} Buying Volume Spike")
        elif curr["close"] < curr["open"]:
            short_points.append(f"{tf_label} Selling Volume Spike")

    if RSI_LONG_MIN <= curr["rsi"] <= RSI_LONG_MAX and curr["rsi"] > prev["rsi"]:
        long_points.append(f"{tf_label} RSI Bullish ({curr['rsi']:.1f})")
    if RSI_SHORT_MIN <= curr["rsi"] <= RSI_SHORT_MAX and curr["rsi"] < prev["rsi"]:
        short_points.append(f"{tf_label} RSI Bearish ({curr['rsi']:.1f})")

    if pd.notna(curr["macd_hist"]) and pd.notna(prev["macd_hist"]):
        if curr["macd"] > curr["macd_signal"] and curr["macd_hist"] > prev["macd_hist"]:
            long_points.append(f"{tf_label} MACD Bullish")
        if curr["macd"] < curr["macd_signal"] and curr["macd_hist"] < prev["macd_hist"]:
            short_points.append(f"{tf_label} MACD Bearish")

    long_valid = len(long_points) >= MIN_SCORE_REQUIRED
    short_valid = len(short_points) >= MIN_SCORE_REQUIRED

    if long_valid and len(long_points) >= len(short_points):
        return "LONG 🟢", len(long_points), long_points, curr, prev
    elif short_valid and len(short_points) >= len(long_points):
        return "SHORT 🔴", len(short_points), short_points, curr, prev

    return None, 0, [], curr, prev


def get_1h_trend_status(df_1h: pd.DataFrame, direction: str) -> str:
    h_curr = df_1h.iloc[-2]
    bullish_1h = (h_curr["ema9"] > h_curr["ema20"]) and (h_curr["close"] > h_curr["ema20"])
    bearish_1h = (h_curr["ema9"] < h_curr["ema20"]) and (h_curr["close"] < h_curr["ema20"])

    if "LONG" in direction:
        return "Aligned 1h Bullish ✅" if bullish_1h else "Counter/Neutral 1h ⚠️"
    else:
        return "Aligned 1h Bearish ✅" if bearish_1h else "Counter/Neutral 1h ⚠️"


# ==============================================================================
# 4. TELEGRAM NOTIFICATION & CHART WITH PASS/FAIL STAMP
# ==============================================================================
def _compute_levels(entry: float, direction: str) -> tuple[float, float, float, float]:
    sl_pct = 0.012
    if "LONG" in direction:
        sl = entry * (1.0 - sl_pct)
        tp1 = entry * (1.0 + sl_pct * 1.5)
        tp2 = entry * (1.0 + sl_pct * 2.5)
        tp3 = entry * (1.0 + sl_pct * 3.0)
    else:
        sl = entry * (1.0 + sl_pct)
        tp1 = entry * (1.0 - sl_pct * 1.5)
        tp2 = entry * (1.0 - sl_pct * 2.5)
        tp3 = entry * (1.0 - sl_pct * 3.0)
    return sl, tp1, tp2, tp3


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
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID or df is None or df.empty:
        return

    plot_df = df.tail(30).reset_index(drop=True)
    x = range(len(plot_df))

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)
    fig.patch.set_facecolor("#0d1117")
    ax.set_facecolor("#0d1117")

    for idx, row in plot_df.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = "#26a69a" if c >= o else "#ef5350"
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.4)
        body_h = abs(c - o) if abs(c - o) > 0 else max(c * 0.0005, 1e-6)
        ax.bar(idx, body_h, bottom=min(o, c), color=color, width=0.6)

    if "ema9" in plot_df.columns:
        ax.plot(x, plot_df["ema9"], color="#00e5ff", label="9 EMA", linewidth=1.3)
    if "ema20" in plot_df.columns:
        ax.plot(x, plot_df["ema20"], color="#ffeb3b", label="20 EMA", linewidth=1.3)

    ax.axhline(y=entry, color="#2196f3", linestyle="-", linewidth=1.3, label=f"Entry: {entry:.4f}")
    ax.axhline(y=sl, color="#f44336", linestyle="--", linewidth=1.3, label=f"SL: {sl:.4f}")
    ax.axhline(y=t1, color="#81c784", linestyle=":", linewidth=1.3, label=f"TP1: {t1:.4f}")
    ax.axhline(y=t2, color="#00e676", linestyle="-.", linewidth=1.5, label=f"TP3: {t2:.4f}")

    ax.set_title(
        f"Hansraj Meghwal | {symbol} ({EARLY_TIMEFRAME})\n{title_text}",
        fontsize=11,
        fontweight="bold",
        color="#ffffff",
        pad=12,
    )
    ax.legend(loc="upper left", fontsize=8, framealpha=0.65)
    ax.grid(True, color="#21262d", linestyle=":", alpha=0.6)

    if stamp_status and stamp_status.upper() in ("PASS", "FAIL"):
        is_pass = stamp_status.upper() == "PASS"
        stamp_text = "PASSED ✓\nTARGET HIT" if is_pass else "FAILED ✗\nSTOP LOSS"
        stamp_color = "#00e676" if is_pass else "#ff5252"
        stamp_bg = "#062e16" if is_pass else "#3b0a0a"

        ax.text(
            0.84,
            0.82,
            stamp_text,
            transform=ax.transAxes,
            fontsize=13,
            fontweight="bold",
            color=stamp_color,
            ha="center",
            va="center",
            rotation=12,
            bbox=dict(
                boxstyle="round,pad=0.45",
                facecolor=stamp_bg,
                edgecolor=stamp_color,
                linewidth=2.5,
                alpha=0.92,
            ),
            zorder=20,
        )

    plt.tight_layout()
    safe_sym = symbol.replace("/", "_")
    chart_path = os.path.join(BASE_DIR, f"high_conf_chart_{safe_sym}.png")
    plt.savefig(chart_path, facecolor="#0d1117", edgecolor="none")
    plt.close(fig)

    try:
        with open(chart_path, "rb") as photo:
            resp = requests.post(
                f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto",
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": caption[:1024]},
                files={"photo": photo},
                timeout=25,
            )
            resp.raise_for_status()
    except Exception as exc:
        print(f"[ERROR] Telegram chart failed for {symbol}: {exc}")
    finally:
        if os.path.exists(chart_path):
            try:
                os.remove(chart_path)
            except Exception:
                pass


def send_telegram_alert(
    symbol: str,
    direction: str,
    score: int,
    matched_list: list[str],
    h1_status: str,
    candle_sig,
    paper_bal: float,
) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram credentials not set; skipping send.")
        return False

    entry = float(candle_sig["close"])
    sl, tp1, tp2, tp3 = _compute_levels(entry, direction)
    reasons_text = "\n".join([f"✅ {item}" for item in matched_list])
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    message = (
        f"<b>{HEADER_NAME}</b>\n"
        f"⚡ <b>HIGH CONFIDENCE SIGNAL</b> ⚡\n"
        f"🪙 <b>Pair:</b> <code>{symbol}</code> ({EARLY_TIMEFRAME} Signal + {CONFIRM_TIMEFRAME} Trend)\n"
        f"🧭 <b>Signal:</b> <b>{direction}</b>\n"
        f"⭐ <b>Score:</b> <code>{score} / 5 Points</code>\n"
        f"🕒 <b>1h Context:</b> <b>{h1_status}</b>\n"
        f"🎯 <b>Entry:</b> <code>{entry:.4f}</code>\n"
        f"🛑 <b>Stop Loss:</b> <code>{sl:.4f}</code>\n"
        f"💰 <b>TP 1 (1:1.5):</b> <code>{tp1:.4f}</code>\n"
        f"💰 <b>TP 2 (1:2.5):</b> <code>{tp2:.4f}</code>\n"
        f"💰 <b>TP 3 (1:3):</b> <code>{tp3:.4f}</code>\n"
        f"💼 <b>Paper Balance:</b> <code>${paper_bal:.2f}</code>\n"
        f"📋 <b>Matched Rules:</b>\n{reasons_text}\n"
        f"🕒 <code>{now_str}</code>"
    )

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        print(f"[SENT] {symbol} ({direction}) · {score}/5 | {h1_status}")
        return True
    except Exception as e:
        print(f"[ERROR] Telegram send failed for {symbol}: {e}")
        return False


# ==============================================================================
# 5. PAPER TRADE ENGINE (OPEN, CHECK SL/TP, LOG & STAMP)
# ==============================================================================
def open_high_conf_paper_trade(
    state: dict,
    symbol: str,
    direction: str,
    candle_sig,
    df_sig: pd.DataFrame,
) -> float:
    open_positions = state.setdefault("open_positions", {})
    bal = float(state.get("balance", INITIAL_BALANCE))

    if symbol in open_positions:
        return bal

    if bal < MARGIN_PER_TRADE:
        print(f"[WARN] {symbol} insufficient paper balance: {bal:.2f}")
        return bal

    entry = float(candle_sig["close"])
    sl, tp1, tp2, tp3 = _compute_levels(entry, direction)
    side = "LONG" if "LONG" in direction else "SHORT"

    open_positions[symbol] = {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "side": side,
        "entry_price": entry,
        "stop_loss": sl,
        "target_1": tp1,
        "target_2": tp2,
        "target_3": tp3,
        "margin_usd": MARGIN_PER_TRADE,
        "leverage": LEVERAGE,
        "opened_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    send_telegram_chart(
        symbol=symbol,
        df=df_sig,
        entry=entry,
        sl=sl,
        t1=tp1,
        t2=tp3,
        title_text=f"PAPER TRADE OPENED ({side})",
        caption=(
            f"{HEADER_NAME} | {symbol} ({side})\n"
            f"Entry: {entry:.4f} | SL: {sl:.4f} | TP3: {tp3:.4f}\n"
            f"Paper Balance: ${bal:.2f}"
        ),
        stamp_status=None,
    )
    return bal


def check_high_conf_paper_trades(state: dict) -> None:
    open_positions = state.get("open_positions", {})
    if not open_positions:
        return

    bal = float(state.get("balance", INITIAL_BALANCE))
    closed_symbols: list[str] = []

    for symbol, pos in open_positions.items():
        try:
            df_latest = fetch_df(symbol, EARLY_TIMEFRAME, limit=60)
            latest = df_latest.iloc[-1]
            high_p = float(latest["high"])
            low_p = float(latest["low"])
        except Exception as e:
            print(f"[WARN] {symbol} paper trade check error: {e}")
            continue

        side = pos["side"]
        entry = float(pos["entry_price"])
        sl = float(pos["stop_loss"])
        tp1 = float(pos.get("target_1", entry))
        tp2 = float(pos.get("target_2", entry))
        tp3 = float(pos.get("target_3", entry))
        margin = float(pos.get("margin_usd", MARGIN_PER_TRADE))
        lev = float(pos.get("leverage", LEVERAGE))
        notional = margin * lev
        qty = notional / entry

        exit_price = None
        exit_reason = None

        if side == "LONG":
            if low_p <= sl:
                exit_price = sl
                exit_reason = "STOP_LOSS"
            elif high_p >= tp3:
                exit_price = tp3
                exit_reason = "TAKE_PROFIT"
        else:
            if high_p >= sl:
                exit_price = sl
                exit_reason = "STOP_LOSS"
            elif low_p <= tp3:
                exit_price = tp3
                exit_reason = "TAKE_PROFIT"

        if exit_reason is not None and exit_price is not None:
            gross_pnl = (exit_price - entry) * qty if side == "LONG" else (entry - exit_price) * qty
            fee = (notional + (exit_price * qty)) * FEE_RATE
            net_pnl = gross_pnl - fee
            bal = round(bal + net_pnl, 2)
            closed_symbols.append(symbol)

            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            append_trade_log(
                {
                    "closed_at_utc": now_str,
                    "strategy": STRATEGY_NAME,
                    "symbol": symbol,
                    "side": side,
                    "entry_price": round(entry, 6),
                    "stop_loss": round(sl, 6),
                    "target_1": round(tp1, 6),
                    "target_2": round(tp2, 6),
                    "target_3": round(tp3, 6),
                    "exit_price": round(exit_price, 6),
                    "exit_reason": exit_reason,
                    "margin_usd": margin,
                    "leverage": lev,
                    "gross_pnl_usd": round(gross_pnl, 2),
                    "fee_usd": round(fee, 2),
                    "net_pnl_usd": round(net_pnl, 2),
                    "balance_after_usd": bal,
                }
            )

            is_pass = exit_reason == "TAKE_PROFIT"
            stamp = "PASS" if is_pass else "FAIL"
            emoji = "🟢" if is_pass else "🔴"
            status_text = "टारगेट (TP3) हिट 🎉" if is_pass else "स्टॉप लॉस (SL) हिट 🛑"

            close_msg = (
                f"<b>{HEADER_NAME}</b>\n"
                f"⚡ <b>HIGH CONF PAPER TRADE CLOSED</b> {emoji}\n"
                f"📌 स्थिति: <b>{status_text}</b>\n"
                f"🪙 Pair: <code>{symbol}</code> | Side: <b>{side}</b>\n"
                f"🎯 Entry: <code>{entry:.4f}</code>\n"
                f"🚪 Exit: <code>{exit_price:.4f}</code>\n"
                f"💵 Net PnL: <b>{net_pnl:+.2f} USD</b> (Fees: ${fee:.2f})\n"
                f"💼 Paper Balance: <b>${bal:.2f}</b>\n"
                f"🕒 {now_str}"
            )
            if TELEGRAM_BOT_TOKEN and TELEGRAM_CHAT_ID:
                try:
                    requests.post(
                        f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage",
                        json={"chat_id": TELEGRAM_CHAT_ID, "text": close_msg, "parse_mode": "HTML"},
                        timeout=15,
                    ).raise_for_status()
                except Exception as exc:
                    print(f"[ERROR] Telegram close alert failed: {exc}")

            send_telegram_chart(
                symbol=symbol,
                df=df_latest,
                entry=entry,
                sl=sl,
                t1=tp1,
                t2=tp3,
                title_text=f"{status_text} ({side})",
                caption=(
                    f"{HEADER_NAME} | {symbol} ({side}) CLOSED\n"
                    f"Entry: {entry:.4f} → Exit: {exit_price:.4f} | Net PnL: {net_pnl:+.2f} USD | Balance: ${bal:.2f}"
                ),
                stamp_status=stamp,
            )

    for sym in closed_symbols:
        del open_positions[sym]

    state["balance"] = bal


# ==============================================================================
# 6. MAIN EXECUTION LOOP
# ==============================================================================
def fetch_df(symbol: str, timeframe: str, limit: int = 100) -> pd.DataFrame:
    ohlcv = exchange.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
    df = pd.DataFrame(ohlcv, columns=["timestamp", "open", "high", "low", "close", "volume"])
    return calculate_indicators(df)


def run_scanner() -> None:
    print(f"Starting ({EARLY_TIMEFRAME} + {CONFIRM_TIMEFRAME}) scanner...")
    state = load_state()
    check_high_conf_paper_trades(state)
    save_state(state)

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
                print(f"[SKIP_DUP_OR_COOLDOWN] {symbol} ({direction}) already sent or in cooldown.")
                time.sleep(0.4)
                continue

            df_1h = fetch_df(symbol, CONFIRM_TIMEFRAME, limit=100)
            h1_status = get_1h_trend_status(df_1h, direction)

            rsi_distance_from_mid = abs(float(candle_sig["rsi"]) - 50.0)
            priority_key = (-score, rsi_distance_from_mid)

            candidates.append(
                {
                    "priority": priority_key,
                    "symbol": symbol,
                    "direction": direction,
                    "score": score,
                    "matched_list": matched_list,
                    "h1_status": h1_status,
                    "candle_ts": candle_ts,
                    "candle_sig": candle_sig,
                    "df_sig": df_sig,
                }
            )

            time.sleep(0.4)
        except Exception as e:
            print(f"[ERROR] Failed scanning {symbol}: {e}")

    candidates.sort(key=lambda x: x["priority"])
    selected = candidates[:MAX_ALERTS_PER_RUN]

    if len(candidates) > MAX_ALERTS_PER_RUN:
        print(f"[CAP] {len(candidates)} signals found; sending top {MAX_ALERTS_PER_RUN}.")

    for item in selected:
        paper_bal = open_high_conf_paper_trade(
            state=state,
            symbol=item["symbol"],
            direction=item["direction"],
            candle_sig=item["candle_sig"],
            df_sig=item["df_sig"],
        )
        sent_ok = send_telegram_alert(
            symbol=item["symbol"],
            direction=item["direction"],
            score=item["score"],
            matched_list=item["matched_list"],
            h1_status=item["h1_status"],
            candle_sig=item["candle_sig"],
            paper_bal=paper_bal,
        )
        if sent_ok:
            record_alert_sent(
                symbol=item["symbol"],
                direction=item["direction"],
                candle_ts=item["candle_ts"],
            )
        save_state(state)
        time.sleep(0.5)

    save_state(state)


if __name__ == "__main__":
    run_scanner()
