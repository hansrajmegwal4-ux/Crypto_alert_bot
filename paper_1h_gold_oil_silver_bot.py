import json
import math
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional
import urllib.parse
import urllib.request

PAPER_STATE_FILE = "paper_trades_1h_coindcx_gold_oil_silver.json"
DEFAULT_INITIAL_CAPITAL = 10000.0
ONE_HOUR_SECONDS = 3600
COINDCX_CANDLES_URL = "https://public.coindcx.com/market_data/candles/"

TELEGRAM_BOT_TOKEN = os.getenv(
    "TELEGRAM_BOT_TOKEN", "8963851584:AAHDD47K5Q20qAURgsBIoMQhBwMfUhdyrxM"
).strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "6292189019").strip()

# CoinDCX पेयर्स (ज़रूरत पड़ने पर अपने CoinDCX मार्केट के अनुसार coindcx_pair अपडेट करें)
ASSETS_CONFIG: Dict[str, dict] = {
    "XAU/USDT": {
        "label": "Gold",
        "coindcx_pair": "B-XAU_USDT",
        "sl_pct": 0.010,
        "t1_rr": 1.0,
        "final_rr": 3.0,
        "capital_risk_pct": 0.10,
        "vol_mult": 1.35,
        "rsi_long_min": 52.0,
        "rsi_long_max": 78.0,
        "rsi_short_min": 22.0,
        "rsi_short_max": 48.0,
    },
    "CL/USDT": {
        "label": "Oil",
        "coindcx_pair": "B-CL_USDT",
        "sl_pct": 0.012,
        "t1_rr": 1.0,
        "final_rr": 3.0,
        "capital_risk_pct": 0.10,
        "vol_mult": 1.30,
        "rsi_long_min": 52.0,
        "rsi_long_max": 76.0,
        "rsi_short_min": 24.0,
        "rsi_short_max": 48.0,
    },
    "XAG/USDT": {
        "label": "Silver",
        "coindcx_pair": "B-XAG_USDT",
        "sl_pct": 0.015,
        "t1_rr": 1.0,
        "final_rr": 3.0,
        "capital_risk_pct": 0.10,
        "vol_mult": 1.40,
        "rsi_long_min": 53.0,
        "rsi_long_max": 78.0,
        "rsi_short_min": 22.0,
        "rsi_short_max": 47.0,
    },
}


# ---------------- इंडिकेटर गणना ----------------

def ema(values: List[float], period: int) -> List[Optional[float]]:
    if len(values) < period:
        return [None] * len(values)
    result: List[Optional[float]] = [None] * (period - 1)
    sma_init = sum(values[:period]) / period
    result.append(sma_init)
    k = 2.0 / (period + 1.0)
    prev = sma_init
    for price in values[period:]:
        prev = (price - prev) * k + prev
        result.append(prev)
    return result


def sma(values: List[float], period: int) -> List[Optional[float]]:
    if len(values) < period:
        return [None] * len(values)
    result: List[Optional[float]] = [None] * (period - 1)
    running_sum = sum(values[:period])
    result.append(running_sum / period)
    for i in range(period, len(values)):
        running_sum += values[i] - values[i - period]
        result.append(running_sum / period)
    return result


def bollinger_bands(closes: List[float], period: int = 20, mult: float = 2.0):
    mid = sma(closes, period)
    upper: List[Optional[float]] = [None] * len(closes)
    lower: List[Optional[float]] = [None] * len(closes)
    bandwidth: List[Optional[float]] = [None] * len(closes)

    for i in range(period - 1, len(closes)):
        window = closes[i - period + 1 : i + 1]
        mean = mid[i]
        assert mean is not None
        variance = sum((x - mean) ** 2 for x in window) / period
        std = math.sqrt(variance)
        u = mean + mult * std
        l = mean - mult * std
        upper[i] = u
        lower[i] = l
        bandwidth[i] = ((u - l) / mean) if mean != 0 else 0.0

    return upper, mid, lower, bandwidth


def rsi_14(closes: List[float], period: int = 14) -> List[Optional[float]]:
    if len(closes) <= period:
        return [None] * len(closes)
    gains = [0.0]
    losses = [0.0]
    for i in range(1, len(closes)):
        diff = closes[i] - closes[i - 1]
        gains.append(max(diff, 0.0))
        losses.append(max(-diff, 0.0))

    avg_gain = sum(gains[1 : period + 1]) / period
    avg_loss = sum(losses[1 : period + 1]) / period

    result: List[Optional[float]] = [None] * period
    rs = (avg_gain / avg_loss) if avg_loss != 0 else float("inf")
    result.append(100.0 - (100.0 / (1.0 + rs)))

    for i in range(period + 1, len(closes)):
        avg_gain = (avg_gain * (period - 1) + gains[i]) / period
        avg_loss = (avg_loss * (period - 1) + losses[i]) / period
        if avg_loss == 0:
            result.append(100.0)
        else:
            rs = avg_gain / avg_loss
            result.append(100.0 - (100.0 / (1.0 + rs)))

    return result


def macd_12_26_9(closes: List[float], fast: int = 12, slow: int = 26, signal: int = 9):
    ema_fast = ema(closes, fast)
    ema_slow = ema(closes, slow)
    macd_line: List[Optional[float]] = [
        (f - s) if (f is not None and s is not None) else None
        for f, s in zip(ema_fast, ema_slow)
    ]

    valid_macd = [x for x in macd_line if x is not None]
    sig_valid = ema(valid_macd, signal)

    signal_line: List[Optional[float]] = [None] * len(closes)
    offset = len(closes) - len(valid_macd)
    for idx, val in enumerate(sig_valid):
        if idx + offset < len(signal_line):
            signal_line[idx + offset] = val

    hist: List[Optional[float]] = [
        (m - s) if (m is not None and s is not None) else None
        for m, s in zip(macd_line, signal_line)
    ]
    return macd_line, signal_line, hist


# ---------------- CoinDCX 1H कैंडल फ़ेच व बंद कैंडल फ़िल्टर ----------------

def fetch_coindcx_1h_candles(pair: str, limit: int = 120) -> List[dict]:
    params = urllib.parse.urlencode({
        "pair": pair,
        "interval": "1h",
        "limit": str(limit),
    })
    url = f"{COINDCX_CANDLES_URL}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=15) as resp:
        raw_data = json.loads(resp.read().decode("utf-8"))

    if not isinstance(raw_data, list):
        return []

    normalized: List[dict] = []
    for item in raw_data:
        if not isinstance(item, dict):
            continue
        t_val = item.get("time", item.get("timestamp", item.get("ts")))
        if t_val is None:
            continue
        t_float = float(t_val)
        open_sec = (t_float / 1000.0) if t_float > 1e11 else t_float
        ts_iso = datetime.fromtimestamp(open_sec, tz=timezone.utc).strftime("%Y-%m-%d %H:%M UTC")
        normalized.append({
            "open": float(item["open"]),
            "high": float(item["high"]),
            "low": float(item["low"]),
            "close": float(item["close"]),
            "volume": float(item.get("volume", 0.0)),
            "open_time_sec": open_sec,
            "ts": ts_iso,
        })

    normalized.sort(key=lambda c: c["open_time_sec"])
    return normalized


def ensure_closed_1h_candles(candles: List[dict], now_epoch_sec: Optional[float] = None) -> List[dict]:
    if not candles:
        return candles
    last = candles[-1]
    if "open_time_sec" in last and last["open_time_sec"] is not None:
        now_sec = now_epoch_sec if now_epoch_sec is not None else datetime.now(timezone.utc).timestamp()
        if (now_sec - float(last["open_time_sec"])) < ONE_HOUR_SECONDS:
            return candles[:-1]
    return candles


# ---------------- 5-पॉइंट सिग्नल मूल्यांकन ----------------

def evaluate_5_point_signal(candles: List[dict], cfg: dict) -> Optional[str]:
    if len(candles) < 35:
        return None

    closes = [float(c["close"]) for c in candles]
    highs = [float(c["high"]) for c in candles]
    lows = [float(c["low"]) for c in candles]
    volumes = [float(c["volume"]) for c in candles]

    ema9 = ema(closes, 9)
    ema20 = ema(closes, 20)
    bb_upper, _, bb_lower, bb_bw = bollinger_bands(closes, 20, 2.0)
    rsi_vals = rsi_14(closes, 14)
    macd_l, sig_l, hist_l = macd_12_26_9(closes, 12, 26, 9)
    vol_sma20 = sma(volumes, 20)

    i = len(candles) - 1
    if any(
        x[i] is None
        for x in [ema9, ema20, bb_upper, bb_lower, bb_bw, rsi_vals, macd_l, sig_l, hist_l, vol_sma20]
    ):
        return None

    c_close = closes[i]
    c_open = float(candles[i]["open"])
    c_high = highs[i]
    c_low = lows[i]
    candle_range = max(c_high - c_low, 1e-9)
    body = abs(c_close - c_open)

    if (body / candle_range) < 0.35:
        return None

    recent_bw = [x for x in bb_bw[max(0, i - 5) : i] if x is not None]
    min_recent_bw = min(recent_bw) if recent_bw else bb_bw[i]
    squeeze_expanding = (bb_bw[i] is not None) and (bb_bw[i] >= min_recent_bw)
    vol_spike = volumes[i] >= (vol_sma20[i] * cfg["vol_mult"])

    if all([
        (c_close > bb_upper[i]) and squeeze_expanding,
        (c_close > ema9[i]) and (ema9[i] >= ema20[i]),
        cfg["rsi_long_min"] <= rsi_vals[i] <= cfg["rsi_long_max"],
        (macd_l[i] > sig_l[i]) and (hist_l[i] > 0) and (i > 0 and hist_l[i - 1] is not None and hist_l[i] >= hist_l[i - 1]),
        vol_spike,
    ]):
        return "LONG"

    if all([
        (c_close < bb_lower[i]) and squeeze_expanding,
        (c_close < ema9[i]) and (ema9[i] <= ema20[i]),
        cfg["rsi_short_min"] <= rsi_vals[i] <= cfg["rsi_short_max"],
        (macd_l[i] < sig_l[i]) and (hist_l[i] < 0) and (i > 0 and hist_l[i - 1] is not None and hist_l[i] <= hist_l[i - 1]),
        vol_spike,
    ]):
        return "SHORT"

    return None


# ---------------- पेपर ट्रेडिंग स्टेट व Telegram अलर्ट ----------------

def load_paper_state() -> dict:
    if os.path.exists(PAPER_STATE_FILE):
        with open(PAPER_STATE_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            if isinstance(data, dict) and "open_trades" in data and "closed_trades" in data:
                data.setdefault("paper_balance", DEFAULT_INITIAL_CAPITAL)
                data.setdefault("sent_events", [])
                return data
    return {
        "paper_balance": DEFAULT_INITIAL_CAPITAL,
        "open_trades": {},
        "closed_trades": [],
        "sent_events": [],
    }


def save_paper_state(state: dict) -> None:
    tmp_path = f"{PAPER_STATE_FILE}.tmp"
    with open(tmp_path, "w", encoding="utf-8") as f:
        json.dump(state, f, indent=2, ensure_ascii=False)
    os.replace(tmp_path, PAPER_STATE_FILE)


def send_telegram_message(text: str) -> None:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": text}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10):
            pass
    except Exception as exc:
        print(f"Telegram send error: {exc}")


def emit_alert(state: dict, event_key: str, message: str) -> Optional[str]:
    if event_key in state["sent_events"]:
        return None
    state["sent_events"].append(event_key)
    if len(state["sent_events"]) > 1500:
        state["sent_events"] = state["sent_events"][-1500:]
    send_telegram_message(message)
    return message


def process_paper_trade(symbol: str, raw_candles: List[dict], state: dict) -> List[str]:
    alerts: List[str] = []
    candles = ensure_closed_1h_candles(raw_candles)
    if not candles:
        return alerts

    cfg = ASSETS_CONFIG[symbol]
    last_candle = candles[-1]
    candle_ts = str(last_candle["ts"])
    high = float(last_candle["high"])
    low = float(last_candle["low"])
    close = float(last_candle["close"])

    trade = state["open_trades"].get(symbol)

    if trade is not None:
        side = trade["side"]
        entry = float(trade["entry"])
        sl = float(trade["sl"])
        t1 = float(trade["t1"])
        target_1_3 = float(trade["target_1_3"])
        t1_hit = bool(trade["t1_hit"])
        risk_amount = float(trade["risk_amount"])

        if side == "LONG":
            if (not t1_hit) and (high >= t1):
                t1_hit = True
                sl = max(sl, entry)
                trade["t1_hit"] = True
                trade["sl"] = sl
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:T1_HIT",
                    f"💰 हंसराज मेघवाल 💰\n📌 [CoinDCX PAPER | {symbol} - {cfg['label']}] T1 (1:1) HIT\n"
                    f"Chart TS: {candle_ts} | SL -> Breakeven: {sl:.4f}\nTarget (1:3): {target_1_3:.4f}",
                )
                if sent:
                    alerts.append(sent)

            if high >= target_1_3:
                pnl = risk_amount * cfg["final_rr"]
                state["paper_balance"] = round(float(state["paper_balance"]) + pnl, 2)
                state["closed_trades"].append(
                    {**trade, "exit": target_1_3, "pnl": round(pnl, 2), "status": "WIN_1_3", "closed_at": candle_ts}
                )
                del state["open_trades"][symbol]
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:WIN_1_3",
                    f"💰 हंसराज मेघवाल 💰\n✅ [CoinDCX PAPER | {symbol} - {cfg['label']}] 1:3 TARGET HIT\n"
                    f"Entry: {entry:.4f} -> Exit: {target_1_3:.4f}\nPnL: +{pnl:.2f} | Balance: {state['paper_balance']:.2f}",
                )
                if sent:
                    alerts.append(sent)
                return alerts

            if low <= sl:
                if t1_hit and abs(sl - entry) < 1e-9:
                    pnl, status = 0.0, "BREAKEVEN_EXIT"
                else:
                    pnl, status = -risk_amount, "SL_HIT"
                state["paper_balance"] = round(float(state["paper_balance"]) + pnl, 2)
                state["closed_trades"].append(
                    {**trade, "exit": sl, "pnl": round(pnl, 2), "status": status, "closed_at": candle_ts}
                )
                del state["open_trades"][symbol]
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:{status}",
                    f"💰 हंसराज मेघवाल 💰\n🛑 [CoinDCX PAPER | {symbol} - {cfg['label']}] {status}\n"
                    f"Entry: {entry:.4f} -> Exit: {sl:.4f}\nPnL: {pnl:+.2f} | Balance: {state['paper_balance']:.2f}",
                )
                if sent:
                    alerts.append(sent)
                return alerts

        elif side == "SHORT":
            if (not t1_hit) and (low <= t1):
                t1_hit = True
                sl = min(sl, entry)
                trade["t1_hit"] = True
                trade["sl"] = sl
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:T1_HIT",
                    f"💰 हंसराज मेघवाल 💰\n📌 [CoinDCX PAPER | {symbol} - {cfg['label']}] T1 (1:1) HIT\n"
                    f"Chart TS: {candle_ts} | SL -> Breakeven: {sl:.4f}\nTarget (1:3): {target_1_3:.4f}",
                )
                if sent:
                    alerts.append(sent)

            if low <= target_1_3:
                pnl = risk_amount * cfg["final_rr"]
                state["paper_balance"] = round(float(state["paper_balance"]) + pnl, 2)
                state["closed_trades"].append(
                    {**trade, "exit": target_1_3, "pnl": round(pnl, 2), "status": "WIN_1_3", "closed_at": candle_ts}
                )
                del state["open_trades"][symbol]
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:WIN_1_3",
                    f"💰 हंसराज मेघवाल 💰\n✅ [CoinDCX PAPER | {symbol} - {cfg['label']}] 1:3 TARGET HIT\n"
                    f"Entry: {entry:.4f} -> Exit: {target_1_3:.4f}\nPnL: +{pnl:.2f} | Balance: {state['paper_balance']:.2f}",
                )
                if sent:
                    alerts.append(sent)
                return alerts

            if high >= sl:
                if t1_hit and abs(sl - entry) < 1e-9:
                    pnl, status = 0.0, "BREAKEVEN_EXIT"
                else:
                    pnl, status = -risk_amount, "SL_HIT"
                state["paper_balance"] = round(float(state["paper_balance"]) + pnl, 2)
                state["closed_trades"].append(
                    {**trade, "exit": sl, "pnl": round(pnl, 2), "status": status, "closed_at": candle_ts}
                )
                del state["open_trades"][symbol]
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:{status}",
                    f"💰 हंसराज मेघवाल 💰\n🛑 [CoinDCX PAPER | {symbol} - {cfg['label']}] {status}\n"
                    f"Entry: {entry:.4f} -> Exit: {sl:.4f}\nPnL: {pnl:+.2f} | Balance: {state['paper_balance']:.2f}",
                )
                if sent:
                    alerts.append(sent)
                return alerts

    if state["open_trades"].get(symbol) is None:
        signal = evaluate_5_point_signal(candles, cfg)
        if signal in ("LONG", "SHORT"):
            entry = close
            price_risk = entry * cfg["sl_pct"]
            risk_amount = round(float(state["paper_balance"]) * cfg["capital_risk_pct"], 2)
            trade_id = f"{symbol}_{candle_ts}"

            if signal == "LONG":
                sl = entry - price_risk
                t1 = entry + (price_risk * cfg["t1_rr"])
                target_1_3 = entry + (price_risk * cfg["final_rr"])
            else:
                sl = entry + price_risk
                t1 = entry - (price_risk * cfg["t1_rr"])
                target_1_3 = entry - (price_risk * cfg["final_rr"])

            state["open_trades"][symbol] = {
                "trade_id": trade_id,
                "symbol": symbol,
                "coindcx_pair": cfg["coindcx_pair"],
                "label": cfg["label"],
                "timeframe": "1h",
                "side": signal,
                "entry": entry,
                "sl": sl,
                "t1": t1,
                "target_1_3": target_1_3,
                "t1_hit": False,
                "risk_amount": risk_amount,
                "opened_at": candle_ts,
            }
            sent = emit_alert(
                state,
                f"{symbol}:{trade_id}:OPEN",
                f"💰 हंसराज मेघवाल 💰\n🚀 [CoinDCX PAPER OPEN 5/5 {signal}] {symbol} ({cfg['label']}) | 1H Close\n"
                f"Pair: {cfg['coindcx_pair']} | TS: {candle_ts}\nEntry: {entry:.4f}\nSL (1x): {sl:.4f}\n"
                f"T1 (1:1 -> BE): {t1:.4f}\nTarget (1:3): {target_1_3:.4f}",
            )
            if sent:
                alerts.append(sent)

    return alerts


def run_coindcx_paper_bot() -> List[str]:
    state = load_paper_state()
    all_alerts: List[str] = []

    for symbol, cfg in ASSETS_CONFIG.items():
        try:
            raw_candles = fetch_coindcx_1h_candles(cfg["coindcx_pair"], limit=120)
            all_alerts.extend(process_paper_trade(symbol, raw_candles, state))
        except Exception as exc:
            print(f"[{symbol} | {cfg['coindcx_pair']}] fetch/process error: {exc}")

    state["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    save_paper_state(state)
    return all_alerts


if __name__ == "__main__":
    for alert in run_coindcx_paper_bot():
        print(alert)
        print("=" * 40)
