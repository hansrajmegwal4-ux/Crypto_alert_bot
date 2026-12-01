import csv
import json
import os
import time
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import requests

# ==========================================
# 1. CONFIGURATION & PAPER TRADE SETTINGS
# ==========================================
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

HEADER_NAME = f"👑 {TRADER_NAME} 👑"

# Watchlist — अपनी ज़रूरत के अनुसार कॉइन्स जोड़/हटा सकते हैं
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


# ==========================================
# 2. STATE / DEDUPLICATION & PAPER LOG
# ==========================================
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
        writer.writerow(row)

def is_already_sent(
    state: dict, symbol: str, side: str, timeframe: str, candle_time: str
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
    state: dict, symbol: str, side: str, timeframe: str, candle_time: str
) -> None:
  alerts = state.setdefault("alerts", {})
  alert_key = f"{symbol}|{side}|{timeframe}|{candle_time}"
  alerts[alert_key] = datetime.now(timezone.utc).timestamp()



# ==========================================
# 3. TELEGRAM NOTIFICATION
# ==========================================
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


# ==========================================
# 4. DATA FETCH (WITH 451 FALLBACKS)
# ==========================================
def _normalize_symbol(symbol: str) -> str:
    clean = symbol.replace("/", "").replace("-", "").replace(":USDT", "").upper()
    if clean == "RNDRUSDT":
        return "RENDERUSDT"
    return clean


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
        rows, columns=["open_time_s", "open", "close", "high", "low", "volume", "turnover"]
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
        rows, columns=["open_time_ms", "open", "high", "low", "close", "volume", "turnover"]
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
            if len(df) >= 35:
                return df
        except Exception as e:
            last_err = e
    raise RuntimeError(f"All OHLCV sources failed for {clean_symbol}: {last_err}")


# ==========================================
# 5. INDICATORS, STRATEGY & PAPER TRADE ENGINE
# ==========================================
def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=FAST_EMA, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=SLOW_EMA, adjust=False).mean()
    df["ema_spread_pct"] = ((df["ema_9"] - df["ema_20"]).abs() / df["ema_20"].replace(0, np.nan)) * 100.0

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
    df["bb_width_pct"] = ((df["bb_upper"] - df["bb_lower"]) / df["bb_mid"].replace(0, np.nan)) * 100.0
    width_12th = df["bb_width_pct"].rolling(window=30, min_periods=10).quantile(0.12)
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
    squeeze_window = df.iloc[-7:-2]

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
    ema_tightness = float(squeeze_window["ema_spread_pct"].max()) if len(squeeze_window) else 999.0
    has_extreme_squeeze = (extreme_squeeze_count >= 2) and (ema_tightness <= 1.5)

    strong_volume = bool(c["vol_strong_spike"]) if pd.notna(c["vol_strong_spike"]) else False
    strong_body = body_curr >= (1.2 * avg_body_curr) if avg_body_curr > 0 else True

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
    down_rsi_confirmed = (rsi_curr <= 45.0) or ((rsi_prev > 50.5) and (rsi_curr < rsi_prev))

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


def format_pair_name(symbol: str) -> str:
    clean = _normalize_symbol(symbol)
    if clean.endswith("USDT"):
        return f"{clean[:-4]}/USDT"
    return symbol


def open_ema_paper_trade(state: dict, symbol: str, setup: dict) -> float:
    open_positions = state.setdefault("open_positions", {})
    balance = float(state.get("balance", INITIAL_BALANCE))

    if symbol in open_positions:
        return balance

    if balance < MARGIN_PER_TRADE:
        print(f"[{symbol}] Insufficient paper balance (${balance:.2f})")
        return balance

    open_positions[symbol] = {
        "strategy": STRATEGY_NAME,
        "symbol": symbol,
        "side": setup["side"],
        "entry_price": float(setup["entry"]),
        "stop_loss": float(setup["stop_loss"]),
        "target_1": float(setup["target_1"]),
        "target_2": float(setup["target_2"]),
        "margin_usd": MARGIN_PER_TRADE,
        "leverage": LEVERAGE,
        "opened_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC"),
    }
    return balance


def check_ema_paper_trades(state: dict) -> None:
    open_positions = state.get("open_positions", {})
    if not open_positions:
        return

    balance = float(state.get("balance", INITIAL_BALANCE))
    closed_symbols = []

    for symbol, pos in open_positions.items():
        try:
            df = fetch_ohlcv_df(symbol, TIMEFRAME, limit=5)
            latest = df.iloc[-1]
            high_p = float(latest["high"])
            low_p = float(latest["low"])
        except Exception as e:
            print(f"[{symbol}] Open paper trade price fetch error: {e}")
            continue

        side = pos["side"]
        entry = float(pos["entry_price"])
        sl = float(pos["stop_loss"])
        t1 = float(pos.get("target_1", entry))
        t2 = float(pos["target_2"])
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
            elif high_p >= t2:
                exit_price = t2
                exit_reason = "TAKE_PROFIT"
        else:
            if high_p >= sl:
                exit_price = sl
                exit_reason = "STOP_LOSS"
            elif low_p <= t2:
                exit_price = t2
                exit_reason = "TAKE_PROFIT"

        if exit_reason is not None:
            if side == "LONG":
                gross_pnl = (exit_price - entry) * qty
            else:
                gross_pnl = (entry - exit_price) * qty

            fee = (notional + (exit_price * qty)) * FEE_RATE
            net_pnl = gross_pnl - fee
            balance = round(balance + net_pnl, 2)
            closed_symbols.append(symbol)

            now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
            append_trade_log({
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
            })

            emoji = "✅" if net_pnl >= 0 else "🛑"
            status_text = (
                "टारगेट (Target 2) हिट"
                if exit_reason == "TAKE_PROFIT"
                else "स्टॉप लॉस (SL) हिट"
            )
            close_msg = (
                f"<b>{HEADER_NAME}</b>\n"
                f"🚨 <b>EMA PAPER TRADE CLOSED</b> 🚨\n"
                f"📌 स्थिति: <b>{status_text}</b>\n"
                f"🪙 <b>Coin Pair:</b> <code>{format_pair_name(symbol)}</code> ({side} | {int(lev)}x)\n"
                f"🎯 <b>Entry:</b> <code>{entry:.4f}</code>\n"
                f"🏁 <b>Exit:</b> <code>{exit_price:.4f}</code>\n"
                f"💰 <b>Net PnL:</b> <b>${net_pnl:+.2f}</b> (Fees: ${fee:.2f})\n"
                f"💼 <b>EMA Paper Balance:</b> <b>${balance:.2f}</b>\n"
                f"🕒 {now_str}"
            )
            send_telegram_alert(close_msg)

    for sym in closed_symbols:
        del open_positions[sym]

    state["balance"] = balance


def format_alert(symbol: str, setup: dict, paper_bal: float) -> str:
    pair = format_pair_name(symbol)
        return (
        f"<b>{HEADER_NAME}</b>\n"
        f"🚨 <b>NEW 9/20 EMA TRADING ALERT</b> 🚨\n\n"
        f"🪙 <b>Coin Pair:</b> <code>{pair}</code>\n"
        f"⏱️ <b>Timeframe:</b> <code>{TIMEFRAME.upper()}</code>\n"
        f"⚡ <b>Direction:</b> {setup['direction_badge']}\n"
        f"🕯️ <b>Candle:</b> <code>{setup['candle_time']}</code>\n"
        f"📊 <b>EMA Levels:</b>\n"
        f"• 9 EMA: <code>{setup['ema_9']:.4f}</code>\n"
        f"• 20 EMA: <code>{setup['ema_20']:.4f}</code>\n"
        f"🎯 <b>Entry Price:</b> <code>{setup['entry']:.4f}</code>\n"
        f"🛑 <b>Stop Loss:</b> <code>{setup['stop_loss']:.4f}</code>\n"
        f"✅ <b>Take Profit Targets:</b>\n"
        f"• Target 1: <code>{setup['target_1']:.4f}</code>\n"
        f"• Target 2 ({setup['rr_ratio']}R): <code>{setup['target_2']:.4f}</code>\n"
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

        # भेजने से ठीक पहले JSON फ़ाइल से ताज़ा state पढ़कर जांचें
        fresh_state = load_state()
        if is_already_sent(fresh_state, symbol, side, TIMEFRAME, candle_time):
          print(f"[{symbol}] Duplicate skipped for {side} ({candle_time})")
          continue

        paper_bal = open_ema_paper_trade(state, symbol, setup)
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
