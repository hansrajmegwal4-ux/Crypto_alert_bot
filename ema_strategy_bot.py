import csv
import json
import os
import time
from datetime import datetime, timezone
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests

# ==============================================================================
# 1. CONFIGURATION & PAPER TRADE SETTINGS
# ==============================================================================
TRADER_NAME = "हंसराज मेघवाल"
STRATEGY_NAME = "EMA_STRATEGY"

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

HEADER_NAME = f"🔱 {TRADER_NAME} 🔱"

SYMBOLS = [
    "BTCUSDT",
    "ETHUSDT",
    "SOLUSDT",
    "BNBUSDT",
    "XRPUSDT",
    "AVAXUSDT",
    "LINKUSDT",
]

TIMEFRAME = "1h"
FAST_EMA = 9
SLOW_EMA = 20
REWARD_RATIO = 3.0
SWING_LOOKBACK = 6

LEVERAGE = 15.0
CAPITAL_SL_PCT = 10.0
CAPITAL_TP_PCT = 30.0

INITIAL_BALANCE = 1000.0
MARGIN_PER_TRADE = 100.0
FEE_RATE = 0.0005

STATE_FILE = "ema_strategy_state.json"
LOG_CSV_FILE = "ema_trades_log.csv"
MAX_STATE_AGE_SECONDS = 60 * 60 * 24 * 7


# ==============================================================================
# 2. STATE / DEDUPLICATION & PAPER LOG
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
                if k not in ("balance", "open_positions", "alerts")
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
        print(f"State load warning: {e}")
        return default_state


def save_state(state: dict) -> None:
    try:
        with open(STATE_FILE, "w", encoding="utf-8") as f:
            json.dump(state, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"State save warning: {e}")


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
        "exit_price",
        "exit_reason",
        "margin_usd",
        "leverage",
        "gross_pnl_usd",
        "fee_usd",
        "net_pnl_usd",
        "balance_after_usd",
    ]
    with open(LOG_CSV_FILE, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        if not file_exists:
            writer.writeheader()
        writer.writerow({k: row.get(k, "") for k in fieldnames})


def is_already_sent(
    state: dict,
    symbol: str,
    side: str,
    timeframe: str,
    candle_time: str,
) -> bool:
    alerts = state.setdefault("alerts", {})
    now_ts = datetime.now(timezone.utc).timestamp()
    cleaned = {
        k: v
        for k, v in alerts.items()
        if isinstance(v, (int, float)) and (now_ts - v) <= MAX_STATE_AGE_SECONDS
    }
    state["alerts"] = cleaned
    alert_key = f"{symbol}|{side}|{timeframe}|{candle_time}"
    return alert_key in cleaned


def mark_alert_sent(
    state: dict,
    symbol: str,
    side: str,
    timeframe: str,
    candle_time: str,
) -> None:
    alerts = state.setdefault("alerts", {})
    alert_key = f"{symbol}|{side}|{timeframe}|{candle_time}"
    alerts[alert_key] = datetime.now(timezone.utc).timestamp()


# ==============================================================================
# 3. TELEGRAM NOTIFICATION & CHART WITH PASS/FAIL STAMP
# ==============================================================================
def _normalize_symbol(symbol: str) -> str:
    clean = symbol.replace("/", "").replace("-", "").replace(":USDT", "")
    if clean == "RNDRUSDT":
        return "RENDERUSDT"
    return clean


def format_pair_name(symbol: str) -> str:
    clean = _normalize_symbol(symbol)
    if clean.endswith("USDT"):
        return f"{clean[:-4]}/USDT"
    return symbol


def send_telegram_alert(message: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing; skipping send.")
        return False

    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = {
        "chat_id": TELEGRAM_CHAT_ID,
        "text": message,
        "parse_mode": "HTML",
    }
    try:
        resp = requests.post(url, json=payload, timeout=15)
        resp.raise_for_status()
        print("Telegram alert sent successfully.")
        return True
    except Exception as e:
        print(f"Telegram error: {e}")
        return False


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
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("Telegram credentials missing; skipping chart send.")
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
        ax.plot([idx, idx], [l, h], color=color, linewidth=1.4)
        body_h = abs(c - o) if abs(c - o) > 0 else max(c * 0.0005, 1e-6)
        ax.bar(idx, body_h, bottom=min(o, c), color=color, width=0.6)

    if "ema_9" in plot_df.columns:
        ax.plot(x, plot_df["ema_9"], color="#00e5ff", label="9 EMA", linewidth=1.3)
    if "ema_20" in plot_df.columns:
        ax.plot(x, plot_df["ema_20"], color="#ffeb3b", label="20 EMA", linewidth=1.3)
    if "bb_upper" in plot_df.columns and "bb_lower" in plot_df.columns:
        ax.plot(x, plot_df["bb_upper"], color="#6e7681", linestyle="--", linewidth=0.8, alpha=0.65)
        ax.plot(x, plot_df["bb_lower"], color="#6e7681", linestyle="--", linewidth=0.8, alpha=0.65)

    ax.axhline(y=entry, color="#2196f3", linestyle="-", linewidth=1.3, label=f"Entry: {entry:.4f}")
    ax.axhline(y=sl, color="#f44336", linestyle="--", linewidth=1.3, label=f"SL: {sl:.4f}")
    ax.axhline(y=t1, color="#81c784", linestyle=":", linewidth=1.3, label=f"T1: {t1:.4f}")
    ax.axhline(y=t2, color="#00e676", linestyle="-.", linewidth=1.5, label=f"T2: {t2:.4f}")

    pair_label = format_pair_name(symbol)
    ax.set_title(
        f"{HEADER_NAME} | {pair_label} ({TIMEFRAME})\n{title_text}",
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
    chart_path = f"ema_chart_{_normalize_symbol(symbol)}.png"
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
        print(f"Telegram chart error: {exc}")
    finally:
        if os.path.exists(chart_path):
            try:
                os.remove(chart_path)
            except Exception:
                pass


# ==============================================================================
# 4. DATA FETCH (WITH 451 FALLBACKS)
# ==============================================================================
def _fetch_binance_vision(clean_symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    url = "https://data-api.binance.vision/api/v3/klines"
    params = {"symbol": clean_symbol, "interval": timeframe, "limit": limit}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    raw = resp.json()

    df = pd.DataFrame(
        raw,
        columns=[
            "open_time",
            "open",
            "high",
            "low",
            "close",
            "volume",
            "close_time",
            "quote_asset_volume",
            "trades",
            "taker_buy_base",
            "taker_buy_quote",
            "ignore",
        ],
    )
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    return df[["open_time", "open", "high", "low", "close", "volume", "timestamp"]]


def _fetch_kucoin(clean_symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    base = clean_symbol[:-4] if clean_symbol.endswith("USDT") else clean_symbol
    kucoin_symbol = f"{base}-USDT"
    tf_map = {
        "15m": "15min",
        "1h": "1hour",
        "4h": "4hour",
        "1d": "1day",
    }
    k_type = tf_map.get(timeframe, "1hour")
    url = "https://api.kucoin.com/api/v1/market/candles"
    params = {"symbol": kucoin_symbol, "type": k_type}
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    data = resp.json().get("data") or []
    if not data:
        raise ValueError(f"Empty KuCoin candles for {kucoin_symbol}")

    rows = list(reversed(data[:limit]))
    df = pd.DataFrame(
        rows,
        columns=["open_time_s", "open", "close", "high", "low", "volume", "turnover"],
    )
    df["open_time"] = df["open_time_s"].astype(np.int64) * 1000
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    return df[["open_time", "open", "high", "low", "close", "volume", "timestamp"]]


def _fetch_bybit(clean_symbol: str, timeframe: str, limit: int) -> pd.DataFrame:
    interval_map = {"15m": "15", "1h": "60", "4h": "240", "1d": "D"}
    b_interval = interval_map.get(timeframe, "60")
    url = "https://api.bybit.com/v5/market/kline"
    params = {
        "category": "spot",
        "symbol": clean_symbol,
        "interval": b_interval,
        "limit": limit,
    }
    resp = requests.get(url, params=params, timeout=15)
    resp.raise_for_status()
    result = (resp.json().get("result") or {}).get("list") or []
    if not result:
        raise ValueError(f"Empty Bybit candles for {clean_symbol}")

    rows = list(reversed(result))
    df = pd.DataFrame(
        rows,
        columns=["open_time_ms", "open", "high", "low", "close", "volume", "turnover"],
    )
    df["open_time"] = df["open_time_ms"].astype(np.int64)
    for col in ["open", "high", "low", "close", "volume"]:
        df[col] = df[col].astype(float)
    df["timestamp"] = pd.to_datetime(df["open_time"], unit="ms", utc=True).dt.strftime(
        "%Y-%m-%d %H:%M UTC"
    )
    return df[["open_time", "open", "high", "low", "close", "volume", "timestamp"]]


def fetch_ohlcv_df(symbol: str, timeframe: str = "1h", limit: int = 120) -> pd.DataFrame:
    clean_symbol = _normalize_symbol(symbol)
    last_err = None
    for fetcher in (_fetch_binance_vision, _fetch_kucoin, _fetch_bybit):
        try:
            df = fetcher(clean_symbol, timeframe, limit)
            if len(df) >= 30:
                return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All OHLCV sources failed for {clean_symbol}: {last_err}")


# ==============================================================================
# 5. INDICATORS, STRATEGY & PAPER TRADE ENGINE
# ==============================================================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=FAST_EMA, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=SLOW_EMA, adjust=False).mean()
    df["ema_spread_pct"] = ((df["ema_9"] - df["ema_20"]).abs() / df["ema_20"]) * 100.0

    delta = df["close"].diff()
    gain = np.where(delta > 0, delta, 0.0)
    loss = np.where(delta < 0, -delta, 0.0)
    avg_gain = pd.Series(gain, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    avg_loss = pd.Series(loss, index=df.index).ewm(alpha=1 / 14, min_periods=14, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0, np.nan)
    df["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    df["bb_mid"] = df["close"].rolling(window=20).mean()
    bb_std = df["close"].rolling(window=20).std()
    df["bb_upper"] = df["bb_mid"] + (2.0 * bb_std)
    df["bb_lower"] = df["bb_mid"] - (2.0 * bb_std)
    df["bb_width_pct"] = ((df["bb_upper"] - df["bb_lower"]) / df["bb_mid"]) * 100.0
    width_12th = df["bb_width_pct"].rolling(window=30, min_periods=10).quantile(0.25)
    df["bb_extreme_squeeze"] = df["bb_width_pct"] <= width_12th

    df["vol_ma20"] = df["volume"].rolling(window=20).mean()
    df["vol_strong_spike"] = df["volume"] >= (1.2 * df["vol_ma20"])
    df["body"] = (df["close"] - df["open"]).abs()
    df["avg_body"] = df["body"].rolling(window=14).mean()

    return df


def build_trade_levels(entry: float, side: str) -> dict:
    price_sl_pct = (CAPITAL_SL_PCT / LEVERAGE) / 100.0
    price_tp_pct = (CAPITAL_TP_PCT / LEVERAGE) / 100.0

    if side == "SHORT":
        stop_loss = entry * (1.0 + price_sl_pct)
        target_2 = entry * (1.0 - price_tp_pct)
        target_1 = entry - ((entry - target_2) / REWARD_RATIO)
    else:
        stop_loss = entry * (1.0 - price_sl_pct)
        target_2 = entry * (1.0 + price_tp_pct)
        target_1 = entry + ((target_2 - entry) / REWARD_RATIO)

    return {
        "entry": entry,
        "stop_loss": stop_loss,
        "target_1": target_1,
        "target_2": target_2,
    }


def analyze_strategy(df: pd.DataFrame) -> dict | None:
    if len(df) < 45:
        return None

    df = add_indicators(df)

    c = df.iloc[-2]
    p = df.iloc[-3]
    squeeze_window = df.iloc[-7:-1]

    ema9_curr = float(c["ema_9"])
    ema20_curr = float(c["ema_20"])
    bb_mid_curr = float(c["bb_mid"])
    bb_upper_curr = float(c["bb_upper"])
    bb_lower_curr = float(c["bb_lower"])

    open_curr = float(c["open"])
    entry = float(c["close"])
    body_curr = float(c["body"])
    avg_body_curr = float(c["avg_body"]) if pd.notna(c["avg_body"]) else 0.0
    rsi_curr = float(c["rsi"]) if pd.notna(c["rsi"]) else 50.0
    rsi_prev = float(p["rsi"]) if pd.notna(p["rsi"]) else 50.0

    extreme_squeeze_count = int(squeeze_window["bb_extreme_squeeze"].fillna(False).sum())
    ema_tightness = float(squeeze_window["ema_spread_pct"].max()) if len(squeeze_window) > 0 else 999.0
    has_extreme_squeeze = (extreme_squeeze_count >= 2) and (ema_tightness <= 2.5)

    strong_volume = bool(c["vol_strong_spike"]) if pd.notna(c["vol_strong_spike"]) else False
    strong_body = body_curr >= (1.2 * avg_body_curr) if avg_body_curr > 0 else False

    up_close_confirmed = (
        (entry > open_curr)
        and (entry > ema20_curr)
        and (entry > bb_mid_curr)
        and (entry >= bb_upper_curr * 0.996 or float(c["high"]) >= bb_upper_curr)
        and strong_volume
        and strong_body
    )
    up_rsi_confirmed = (rsi_curr >= 55.0) or ((rsi_prev < 50.5) and (rsi_curr > rsi_prev))

    if has_extreme_squeeze and up_close_confirmed and up_rsi_confirmed:
        levels = build_trade_levels(entry, "LONG")
        return {
            "side": "LONG",
            "direction_badge": "🟢 LONG (Extreme Squeeze UP Breakout)",
            "candle_time": str(c["timestamp"]),
            "ema_9": ema9_curr,
            "ema_20": ema20_curr,
            "trail_exit": ema20_curr,
            "rr_ratio": REWARD_RATIO,
            **levels,
        }

    down_close_confirmed = (
        (entry < open_curr)
        and (entry < ema20_curr)
        and (entry < bb_mid_curr)
        and (entry <= bb_lower_curr * 1.004 or float(c["low"]) <= bb_lower_curr)
        and strong_volume
        and strong_body
    )
    down_rsi_confirmed = (rsi_curr <= 45.0) or ((rsi_prev > 49.5) and (rsi_curr < rsi_prev))

    if has_extreme_squeeze and down_close_confirmed and down_rsi_confirmed:
        levels = build_trade_levels(entry, "SHORT")
        return {
            "side": "SHORT",
            "direction_badge": "🔴 SHORT (Extreme Squeeze DOWN Breakdown)",
            "candle_time": str(c["timestamp"]),
            "ema_9": ema9_curr,
            "ema_20": ema20_curr,
            "trail_exit": ema20_curr,
            "rr_ratio": REWARD_RATIO,
            **levels,
        }

    return None


def open_ema_paper_trade(state: dict, symbol: str, setup: dict, df_ind: pd.DataFrame) -> float:
    open_positions = state.setdefault("open_positions", {})
    balance = float(state.get("balance", INITIAL_BALANCE))

    if symbol in open_positions:
        return balance

    if balance < MARGIN_PER_TRADE:
        print(f"[{symbol}] insufficient paper balance ({balance:.2f})")
        return balance

    entry_price = float(setup["entry"])
    sl_price = float(setup["stop_loss"])
    t1_price = float(setup["target_1"])
    t2_price = float(setup["target_2"])
    side = str(setup["side"])

    open_positions[symbol] = {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "side": side,
        "entry_price": entry_price,
        "stop_loss": sl_price,
        "target_1": t1_price,
        "target_2": t2_price,
        "margin_usd": MARGIN_PER_TRADE,
        "leverage": LEVERAGE,
        "t1_hit": False,
        "opened_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }

    open_caption = (
        f"{HEADER_NAME}\n"
        f"🏦 EMA PAPER TRADE OPENED ({LEVERAGE:.0f}x)\n"
        f"🪙 Pair: {format_pair_name(symbol)} | Side: {side}\n"
        f"🎯 Entry: {entry_price:.4f}\n"
        f"🛑 SL: {sl_price:.4f}\n"
        f"✅ T1: {t1_price:.4f}\n"
        f"🚀 T2: {t2_price:.4f}\n"
        f"💼 Balance: ${balance:.2f}"
    )
    send_telegram_chart(
        symbol=symbol,
        df=df_ind,
        entry=entry_price,
        sl=sl_price,
        t1=t1_price,
        t2=t2_price,
        title_text=f"PAPER TRADE OPENED ({side})",
        caption=open_caption,
        stamp_status=None,
    )
    return balance


def check_ema_paper_trades(state: dict) -> None:
    open_positions = state.get("open_positions", {})
    if not open_positions:
        return

    balance = float(state.get("balance", INITIAL_BALANCE))
    closed_symbols = []

    for symbol, pos in open_positions.items():
        try:
            raw_df = fetch_ohlcv_df(symbol, TIMEFRAME, limit=60)
            df_ind = add_indicators(raw_df)
            latest = df_ind.iloc[-1]
            high_p = float(latest["high"])
            low_p = float(latest["low"])
        except Exception as e:
            print(f"[{symbol}] Open paper trade price fetch error: {e}")
            continue

        side = pos["side"]
        entry = float(pos["entry_price"])
        sl = float(pos["stop_loss"])
        t1 = float(pos.get("target_1", entry))
        t2 = float(pos.get("target_2"))
        margin = float(pos.get("margin_usd", MARGIN_PER_TRADE))
        lev = float(pos.get("leverage", LEVERAGE))
        notional = margin * lev
        qty = notional / entry

        exit_price = None
        exit_reason = None

        if side == "LONG":
            if high_p >= t2:
                exit_price = t2
                exit_reason = "TAKE_PROFIT"
            else:
                if not pos.get("t1_hit") and high_p >= t1:
                    pos["t1_hit"] = True
                    t1_caption = (
                        f"{HEADER_NAME}\n"
                        f"🏦 EMA PAPER TRADE UPDATE — TARGET 1 HIT ✅\n"
                        f"🪙 Pair: {format_pair_name(symbol)} | Side: LONG\n"
                        f"🎯 Entry: {entry:.4f} | T1: {t1:.4f}\n"
                        f"🚀 Next T2: {t2:.4f} | SL: {sl:.4f}"
                    )
                    send_telegram_chart(
                        symbol=symbol,
                        df=df_ind,
                        entry=entry,
                        sl=sl,
                        t1=t1,
                        t2=t2,
                        title_text="TARGET 1 HIT — LONG",
                        caption=t1_caption,
                        stamp_status=None,
                    )
                if low_p <= sl:
                    exit_price = sl
                    exit_reason = "STOP_LOSS"
        else:
            if low_p <= t2:
                exit_price = t2
                exit_reason = "TAKE_PROFIT"
            else:
                if not pos.get("t1_hit") and low_p <= t1:
                    pos["t1_hit"] = True
                    t1_caption = (
                        f"{HEADER_NAME}\n"
                        f"🏦 EMA PAPER TRADE UPDATE — TARGET 1 HIT ✅\n"
                        f"🪙 Pair: {format_pair_name(symbol)} | Side: SHORT\n"
                        f"🎯 Entry: {entry:.4f} | T1: {t1:.4f}\n"
                        f"🚀 Next T2: {t2:.4f} | SL: {sl:.4f}"
                    )
                    send_telegram_chart(
                        symbol=symbol,
                        df=df_ind,
                        entry=entry,
                        sl=sl,
                        t1=t1,
                        t2=t2,
                        title_text="TARGET 1 HIT — SHORT",
                        caption=t1_caption,
                        stamp_status=None,
                    )
                if high_p >= sl:
                    exit_price = sl
                    exit_reason = "STOP_LOSS"

        if exit_reason is not None and exit_price is not None:
            if side == "LONG":
                gross_pnl = (exit_price - entry) * qty
            else:
                gross_pnl = (entry - exit_price) * qty

            fee = (notional + (exit_price * qty)) * FEE_RATE
            net_pnl = gross_pnl - fee
            balance = round(balance + net_pnl, 2)
            closed_symbols.append(symbol)

            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            append_trade_log(
                {
                    "closed_at_utc": now_str,
                    "strategy": STRATEGY_NAME,
                    "symbol": format_pair_name(symbol),
                    "side": side,
                    "entry_price": round(entry, 6),
                    "stop_loss": round(sl, 6),
                    "target_1": round(t1, 6),
                    "target_2": round(t2, 6),
                    "exit_price": round(exit_price, 6),
                    "exit_reason": exit_reason,
                    "margin_usd": margin,
                    "leverage": lev,
                    "gross_pnl_usd": round(gross_pnl, 2),
                    "fee_usd": round(fee, 2),
                    "net_pnl_usd": round(net_pnl, 2),
                    "balance_after_usd": balance,
                }
            )

            is_pass = exit_reason == "TAKE_PROFIT"
            stamp = "PASS" if is_pass else "FAIL"
            emoji = "🟢" if is_pass else "🔴"
            status_text = "टारगेट (Target 2) हिट 🎉" if is_pass else "स्टॉप लॉस (SL) हिट 🛑"

            close_msg = (
                f"<b>{HEADER_NAME}</b>\n"
                f"🏦 <b>EMA PAPER TRADE CLOSED</b> {emoji}\n"
                f"📌 स्थिति: <b>{status_text}</b>\n"
                f"🪙 Coin Pair: <code>{format_pair_name(symbol)}</code>\n"
                f"🎯 Entry: <code>{entry:.4f}</code>\n"
                f"🚪 Exit: <code>{exit_price:.4f}</code>\n"
                f"💵 Net PnL: <b>{net_pnl:+.2f} USD</b> (Fees: ${fee:.2f})\n"
                f"💼 EMA Paper Balance: <b>${balance:.2f}</b>\n"
                f"🕒 {now_str}"
            )
            send_telegram_alert(close_msg)
            send_telegram_chart(
                symbol=symbol,
                df=df_ind,
                entry=entry,
                sl=sl,
                t1=t1,
                t2=t2,
                title_text=f"{status_text} ({side})",
                caption=(
                    f"{HEADER_NAME}\n"
                    f"🏦 EMA PAPER TRADE CLOSED ({format_pair_name(symbol)} | {side})\n"
                    f"🎯 Entry: {entry:.4f} → Exit: {exit_price:.4f}\n"
                    f"💵 Net PnL: {net_pnl:+.2f} USD | Balance: ${balance:.2f}"
                ),
                stamp_status=stamp,
            )

    for sym in closed_symbols:
        del open_positions[sym]

    state["balance"] = balance


def format_alert(symbol: str, setup: dict, paper_bal: float) -> str:
    pair = format_pair_name(symbol)
    return (
        f"<b>{HEADER_NAME}</b>\n"
        f"🏦 <b>NEW 9/20 EMA TRADING ALERT</b>\n"
        f"🪙 Coin Pair: <code>{pair}</code>\n"
        f"⏱ Timeframe: <code>{TIMEFRAME.upper()}</code>\n"
        f"🧭 Direction: <b>{setup['direction_badge']}</b>\n"
        f"🕯 Candle: <code>{setup['candle_time']}</code>\n"
        f"📉 EMA Levels:\n"
        f"• 9 EMA: <code>{setup['ema_9']:.4f}</code>\n"
        f"• 20 EMA: <code>{setup['ema_20']:.4f}</code>\n"
        f"🎯 Entry Price: <code>{setup['entry']:.4f}</code>\n"
        f"🛑 Stop Loss: <code>{setup['stop_loss']:.4f}</code>\n"
        f"💰 Take Profit Targets:\n"
        f"• Target 1: <code>{setup['target_1']:.4f}</code>\n"
        f"• Target 2 ({setup['rr_ratio']}R): <code>{setup['target_2']:.4f}</code>\n"
        f"💼 Paper Balance: <code>${paper_bal:.2f}</code>"
    )


def run_once() -> None:
    state = load_state()
    check_ema_paper_trades(state)
    save_state(state)

    for symbol in SYMBOLS:
        try:
            df = fetch_ohlcv_df(symbol, TIMEFRAME, limit=120)
            setup = analyze_strategy(df)
            if setup:
                candle_time = str(setup["candle_time"])
                side = str(setup["side"])

                fresh_state = load_state()
                if is_already_sent(fresh_state, symbol, side, TIMEFRAME, candle_time):
                    print(f"[{symbol}] Duplicate skipped for {side} | {candle_time}")
                    continue

                df_ind = add_indicators(df)
                paper_bal = open_ema_paper_trade(state, symbol, setup, df_ind)
                sent = send_telegram_alert(format_alert(symbol, setup, paper_bal))
                if sent:
                    mark_alert_sent(state, symbol, side, TIMEFRAME, candle_time)
                    save_state(state)
                else:
                    print(f"[{symbol}] Telegram send failed.")
            else:
                print(f"[{symbol}] No setup matched.")
        except Exception as e:
            print(f"[{symbol}] Error: {e}")
            time.sleep(0.25)

        save_state(state)
        time.sleep(0.25)

    save_state(state)


if __name__ == "__main__":
    run_once()
