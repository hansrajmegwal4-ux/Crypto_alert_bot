import json
import math
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import urllib.parse
import urllib.request

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


PAPER_STATE_FILE = "paper_trades_1h_coindcx_gold_oil_silver.json"
CHART_FILE = Path("paper_trade_gold_oil_silver_chart.png")
DEFAULT_INITIAL_CAPITAL = 10000.0
ONE_HOUR_SECONDS = 3600
COINDCX_CANDLES_URL = "https://public.coindcx.com/market_data/candles/"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
BOT_SCRIPT_NAME = Path(__file__).name


# CoinDCX पैर (समय पड़ने पर अपने CoinDCX मार्केट के अनुसार coindcx_pair अपडेट करें)
ASSETS_CONFIG: Dict[str, dict] = {
    "XAU/USDT": {
        "label": "Gold",
        "coindcx_pair": "B-XAU_USDT",
        "fallback_ticker": "GC=F",
        "sl_pct": 0.010,
        "t1_rr": 1.0,
        "final_rr": 3.0,
        "capital_risk_pct": 0.10,
        "vol_mult": 1.20,
        "rsi_long_min": 52.0,
        "rsi_long_max": 78.0,
        "rsi_short_min": 22.0,
        "rsi_short_max": 48.0,
    },
    "CL/USDT": {
        "label": "Oil",
        "coindcx_pair": "B-CL_USDT",
        "fallback_ticker": "CL=F",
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
        "fallback_ticker": "SI=F",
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


def _with_source_header(text: str) -> str:
    header = f"📄 Source: {BOT_SCRIPT_NAME}"
    if text.startswith(header):
        return text
    return f"{header}\n{text}"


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


def bollinger_bands(
    closes: List[float], period: int = 20, mult: float = 2.0
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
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


def macd_12_26_9(
    closes: List[float], fast: int = 12, slow: int = 26, signal: int = 9
) -> Tuple[List[Optional[float]], List[Optional[float]], List[Optional[float]]]:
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


# ---------------- डेटा लेना (CoinDCX + Fallback) व बंद कैंडल निकालना ----------------
def _normalize_candle_list(raw_data: list) -> List[dict]:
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
        normalized.append(
            {
                "open": float(item["open"]),
                "high": float(item["high"]),
                "low": float(item["low"]),
                "close": float(item["close"]),
                "volume": float(item.get("volume", 0.0)),
                "open_time_sec": open_sec,
                "ts": ts_iso,
            }
        )
    normalized.sort(key=lambda c: c["open_time_sec"])
    return normalized


def fetch_coindcx_1h_candles(pair: str, limit: int = 120) -> List[dict]:
    pairs_to_try = [pair]
    if pair.startswith("B-"):
        pairs_to_try.append(pair[2:].replace("_", ""))
        pairs_to_try.append(pair[2:])

    urls: List[str] = []
    for p in pairs_to_try:
        q = urllib.parse.urlencode({"pair": p, "interval": "1h", "limit": str(limit)})
        urls.append(f"{COINDCX_CANDLES_URL}?{q}")
        urls.append(f"https://public.coindcx.com/market_data/v3/candles?{q}")

    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
            with urllib.request.urlopen(req, timeout=15) as resp:
                raw_text = resp.read().decode("utf-8", errors="replace")
                raw_data = json.loads(raw_text)
                if not isinstance(raw_data, list) or len(raw_data) == 0:
                    print(f"[GOLD/OIL/SILVER][DEBUG] empty/non-list from {url}: {raw_text[:120]}")
                    continue
                normalized = _normalize_candle_list(raw_data)
                if normalized:
                    return normalized
        except Exception as exc:
            print(f"[GOLD/OIL/SILVER][DEBUG] fetch failed for {url}: {exc}")

    return []


def fetch_fallback_1h_candles(ticker: str, limit: int = 120) -> List[dict]:
    try:
        import yfinance as yf

        df = yf.download(ticker, period="10d", interval="1h", progress=False, auto_adjust=False)
        if df is None or df.empty:
            return []
        if hasattr(df.columns, "nlevels") and df.columns.nlevels > 1:
            df.columns = df.columns.get_level_values(0)

        candles: List[dict] = []
        for idx, row in df.tail(limit).iterrows():
            ts_dt = idx.to_pydatetime()
            if ts_dt.tzinfo is None:
                ts_dt = ts_dt.replace(tzinfo=timezone.utc)
            else:
                ts_dt = ts_dt.astimezone(timezone.utc)
            open_sec = ts_dt.timestamp()
            candles.append(
                {
                    "open": float(row["Open"]),
                    "high": float(row["High"]),
                    "low": float(row["Low"]),
                    "close": float(row["Close"]),
                    "volume": float(row.get("Volume", 0.0) or 0.0),
                    "open_time_sec": open_sec,
                    "ts": ts_dt.strftime("%Y-%m-%d %H:%M UTC"),
                }
            )
        candles.sort(key=lambda c: c["open_time_sec"])
        return candles
    except Exception as exc:
        print(f"[GOLD/OIL/SILVER][DEBUG] fallback yfinance failed for {ticker}: {exc}")
        return []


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
        for x in (ema9, ema20, bb_upper, bb_lower, bb_bw, rsi_vals, macd_l, sig_l, hist_l, vol_sma20)
    ):
        return None

    c_close = closes[i]
    c_open = float(candles[i]["open"])
    c_high = highs[i]
    c_low = lows[i]
    candle_range = max(c_high - c_low, 1e-9)
    body = abs(c_close - c_open)

    if (body / candle_range) < 0.15:
        return None

    recent_bw = [x for x in bb_bw[max(0, i - 5) : i] if x is not None]
    min_recent_bw = min(recent_bw) if recent_bw else bb_bw[i]
    squeeze_expanding = (bb_bw[i] is not None) and (bb_bw[i] >= min_recent_bw)
    val_spike = volumes[i] >= (vol_sma20[i] * cfg["vol_mult"])

    if all(
        [
            (c_close > bb_upper[i]) and squeeze_expanding,
            (c_close > ema9[i]) and (ema9[i] >= ema20[i]),
            cfg["rsi_long_min"] <= rsi_vals[i] <= cfg["rsi_long_max"],
            (macd_l[i] > sig_l[i]) and (hist_l[i] > 0) and (i > 0 and hist_l[i - 1] is not None and hist_l[i] > hist_l[i - 1]),
            val_spike,
        ]
    ):
        return "LONG"

    if all(
        [
            (c_close < bb_lower[i]) and squeeze_expanding,
            (c_close < ema9[i]) and (ema9[i] <= ema20[i]),
            cfg["rsi_short_min"] <= rsi_vals[i] <= cfg["rsi_short_max"],
            (macd_l[i] < sig_l[i]) and (hist_l[i] < 0) and (i > 0 and hist_l[i - 1] is not None and hist_l[i] < hist_l[i - 1]),
            val_spike,
        ]
    ):
        return "SHORT"

    return None


# ---------------- पेपर ट्रेड स्टेट व Telegram अलर्ट ----------------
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


def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[GOLD/OIL/SILVER][WARN] Telegram Bot Token या Chat ID मौजूद नहीं है।")
        return False
    payload_text = _with_source_header(text)
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    payload = urllib.parse.urlencode({"chat_id": TELEGRAM_CHAT_ID, "text": payload_text}).encode("utf-8")
    req = urllib.request.Request(url, data=payload, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=15) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
            ok = bool(parsed.get("ok"))
            print(f"[GOLD/OIL/SILVER][TG] sendMessage ok={ok}")
            return ok
    except Exception as exc:
        print(f"[GOLD/OIL/SILVER][ERROR] Telegram send error: {exc}")
        return False


def generate_asset_chart(
    candles: List[dict],
    symbol: str,
    label: str,
    side: str,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    stage_label: str,
    stamp_type: Optional[str] = None,
    out_path: Path = CHART_FILE,
) -> Path:
    sub = candles[-50:]
    closes = [float(c["close"]) for c in sub]
    ema9_vals = ema(closes, 9)
    ema20_vals = ema(closes, 20)

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    fig.patch.set_facecolor("#0f131a")
    ax.set_facecolor("#0f131a")

    for idx, row in enumerate(sub):
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = "#26a69a" if c >= o else "#ef5350"
        ax.vlines(idx, l, h, color=color, linewidth=1.1)
        body_low = min(o, c)
        body_h = max(abs(c - o), (h - l) * 0.05, 1e-9)
        ax.add_patch(
            plt.Rectangle(
                (idx - 0.32, body_low),
                0.64,
                body_h,
                facecolor=color,
                edgecolor=color,
            )
        )

    valid_e9_x = [idx for idx, v in enumerate(ema9_vals) if v is not None]
    valid_e9_y = [v for v in ema9_vals if v is not None]
    if valid_e9_x:
        ax.plot(valid_e9_x, valid_e9_y, color="#94a3b8", linewidth=1.2, label="EMA 9")

    valid_e20_x = [idx for idx, v in enumerate(ema20_vals) if v is not None]
    valid_e20_y = [v for v in ema20_vals if v is not None]
    if valid_e20_x:
        ax.plot(valid_e20_x, valid_e20_y, color="#ffa726", linewidth=1.2, label="EMA 20")

    ax.axhline(entry, color="#ffffff", linestyle="-.", linewidth=1.3, label=f"Entry: {entry:.4f}")
    ax.axhline(t1, color="#66bb6a", linestyle="--", linewidth=1.35, label=f"Target 1: {t1:.4f}")
    ax.axhline(t2, color="#4dd0e1", linestyle="-.", linewidth=1.35, label=f"Target 2 (1:3): {t2:.4f}")
    ax.axhline(sl, color="#ff5252", linestyle=":", linewidth=1.4, label=f"Stop Loss: {sl:.4f}")

    ax.set_title(f"{stage_label} | {symbol} ({label}) - {side}", color="#e2e8f0", fontsize=10.5, pad=10)
    ax.tick_params(colors="#94a3b8", labelsize=8.5)
    ax.grid(True, linestyle="--", alpha=0.18, color="#94a3b8")
    ax.legend(
        loc="upper left",
        fontsize=8,
        facecolor="#1a202c",
        edgecolor="#374151",
        labelcolor="#e2e8f0",
    )

    if stamp_type in ("T1", "PASS", "FAIL"):
        if stamp_type == "T1":
            stamp_text = "TARGET 1 HIT"
            stamp_color = "#38bdf8"
            stamp_bg = "#082f49"
        elif stamp_type == "PASS":
            stamp_text = "PASSED (TARGET 2 HIT)"
            stamp_color = "#4ade80"
            stamp_bg = "#052e16"
        else:
            stamp_text = "FAILED (SL HIT)"
            stamp_color = "#f87171"
            stamp_bg = "#450a0a"

        ax.text(
            0.66,
            0.80,
            stamp_text,
            transform=ax.transAxes,
            fontsize=10.5,
            fontweight="bold",
            color=stamp_color,
            ha="center",
            va="center",
            rotation=15,
            bbox=dict(
                boxstyle="round,pad=0.4",
                facecolor=stamp_bg,
                edgecolor=stamp_color,
                alpha=0.88,
            ),
            zorder=20,
        )

    plt.tight_layout()
    plt.savefig(out_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def send_telegram_photo(photo_path: Path, caption: str, fallback_text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        return False
    payload_caption = _with_source_header(caption)[:1020]
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(photo_path, "rb") as img_file:
            ok = requests_photo_multipart(url, TELEGRAM_CHAT_ID, payload_caption, img_file.read())
            print(f"[GOLD/OIL/SILVER][TG] sendPhoto ok={ok}")
            if not ok:
                return send_telegram_message(fallback_text)
            return ok
    except Exception as exc:
        print(f"[GOLD/OIL/SILVER][ERROR] Telegram photo error: {exc}")
        return send_telegram_message(fallback_text)


def requests_photo_multipart(url: str, chat_id: str, caption: str, img_bytes: bytes) -> bool:
    boundary = "----WebKitFormBoundary7MA4YWxkTrZu0gW"
    lines: List[bytes] = []

    def add_field(name: str, value: str) -> None:
        lines.append(f"--{boundary}\r\n".encode("utf-8"))
        lines.append(f'Content-Disposition: form-data; name="{name}"\r\n\r\n'.encode("utf-8"))
        lines.append(f"{value}\r\n".encode("utf-8"))

    add_field("chat_id", chat_id)
    add_field("caption", caption)

    lines.append(f"--{boundary}\r\n".encode("utf-8"))
    lines.append(
        f'Content-Disposition: form-data; name="photo"; filename="{CHART_FILE.name}"\r\n'.encode("utf-8")
    )
    lines.append(b"Content-Type: image/png\r\n\r\n")
    lines.append(img_bytes)
    lines.append(b"\r\n")
    lines.append(f"--{boundary}--\r\n".encode("utf-8"))

    body = b"".join(lines)
    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        parsed = json.loads(resp.read().decode("utf-8"))
        return bool(parsed.get("ok"))


def emit_alert(
    state: dict,
    event_key: str,
    message: str,
    candles: Optional[List[dict]] = None,
    symbol: str = "",
    label: str = "",
    side: str = "",
    entry: float = 0.0,
    sl: float = 0.0,
    t1: float = 0.0,
    t2: float = 0.0,
    stage_label: str = "",
    stamp_type: Optional[str] = None,
) -> Optional[str]:
    if event_key in state["sent_events"]:
        return None

    delivered = False
    if candles and len(candles) >= 5 and symbol:
        try:
            chart_path = generate_asset_chart(
                candles=candles,
                symbol=symbol,
                label=label,
                side=side,
                entry=entry,
                sl=sl,
                t1=t1,
                t2=t2,
                stage_label=stage_label,
                stamp_type=stamp_type,
            )
            delivered = send_telegram_photo(chart_path, message, message)
        except Exception as exc:
            print(f"[GOLD/OIL/SILVER] Chart build error for {symbol}: {exc}")
            delivered = send_telegram_message(message)
    else:
        delivered = send_telegram_message(message)

    if delivered:
        state["sent_events"].append(event_key)
        if len(state["sent_events"]) > 1500:
            state["sent_events"] = state["sent_events"][-1500:]
    return message


def process_paper_trade(symbol: str, raw_candles: List[dict], state: dict) -> List[str]:
    alerts: List[str] = []
    candles = ensure_closed_1h_candles(raw_candles)
    if not candles:
        print(f"[GOLD/OIL/SILVER][WARN] {symbol}: closed 1H candles खाली हैं।")
        return alerts

    cfg = ASSETS_CONFIG[symbol]
    label = cfg["label"]
    last_candle = candles[-1]
    candle_ts = str(last_candle["ts"])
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
        opened_at_str = str(trade.get("opened_at", ""))

        check_candles = candles
        if opened_at_str:
            after_open = [c for c in candles if str(c.get("ts", "")) >= opened_at_str]
            if after_open:
                check_candles = after_open

        high = max(float(c["high"]) for c in check_candles)
        low = min(float(c["low"]) for c in check_candles)

        if side == "LONG":
            if (not t1_hit) and (high >= t1):
                t1_hit = True
                sl = max(sl, entry)
                trade["t1_hit"] = True
                trade["sl"] = sl
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - LONG]\n"
                    f"✅ TARGET 1 HIT | TS: {candle_ts} | SL -> Breakeven ({sl:.4f})"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:T1_HIT",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="TARGET 1 COMPLETED",
                    stamp_type="T1",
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
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - LONG]\n"
                    f"🏆 TARGET 2 (1:3) COMPLETED - PASSED | Entry: {entry:.4f} -> Exit: {target_1_3:.4f} | PnL: +{pnl:.2f}"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:WIN_1_3",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="TARGET 2 COMPLETED - PASSED",
                    stamp_type="PASS",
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
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - LONG]\n"
                    f"🛑 {status} - FAILED | Entry: {entry:.4f} -> Exit: {sl:.4f} | PnL: {pnl:.2f}"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:{status}",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="SL HIT - FAILED",
                    stamp_type="FAIL",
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
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - SHORT]\n"
                    f"✅ TARGET 1 HIT | TS: {candle_ts} | SL -> Breakeven ({sl:.4f})"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:T1_HIT",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="TARGET 1 COMPLETED",
                    stamp_type="T1",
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
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - SHORT]\n"
                    f"🏆 TARGET 2 (1:3) COMPLETED - PASSED | Entry: {entry:.4f} -> Exit: {target_1_3:.4f} | PnL: +{pnl:.2f}"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:WIN_1_3",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="TARGET 2 COMPLETED - PASSED",
                    stamp_type="PASS",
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
                msg = (
                    f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER | {symbol} ({label}) - SHORT]\n"
                    f"🛑 {status} - FAILED | Entry: {entry:.4f} -> Exit: {sl:.4f} | PnL: {pnl:.2f}"
                )
                sent = emit_alert(
                    state,
                    f"{symbol}:{trade['trade_id']}:{status}",
                    msg,
                    candles=candles,
                    symbol=symbol,
                    label=label,
                    side=side,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=target_1_3,
                    stage_label="SL HIT - FAILED",
                    stamp_type="FAIL",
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
                "label": label,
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
            msg = (
                f"🔱 हंसराज मेघवाल 🔱 [CoinDCX PAPER OPEN 5/5 ({signal}) - {symbol} ({label})]\n"
                f"Pair: {cfg['coindcx_pair']} | TS: {candle_ts}\n"
                f"Entry: {entry:.4f} | T1 (1:1): {t1:.4f} | Target 2 (1:3): {target_1_3:.4f} | SL: {sl:.4f}"
            )
            sent = emit_alert(
                state,
                f"{symbol}:{trade_id}:OPEN",
                msg,
                candles=candles,
                symbol=symbol,
                label=label,
                side=signal,
                entry=entry,
                sl=sl,
                t1=t1,
                t2=target_1_3,
                stage_label="NEW 1H PAPER TRADE ENTRY",
                stamp_type=None,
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
            source_tag = "coindcx"
            if not raw_candles and cfg.get("fallback_ticker"):
                raw_candles = fetch_fallback_1h_candles(cfg["fallback_ticker"], limit=120)
                source_tag = f"fallback:{cfg['fallback_ticker']}"
            print(f"[GOLD/OIL/SILVER][INFO] {symbol} ({cfg['coindcx_pair']} | {source_tag}): {len(raw_candles)} candles")
            all_alerts.extend(process_paper_trade(symbol, raw_candles, state))
        except Exception as exc:
            print(f"[GOLD/OIL/SILVER][ERROR] [{symbol} ({cfg['coindcx_pair']})] fetch/process error: {exc}")

    state["last_run_utc"] = datetime.now(timezone.utc).isoformat()
    save_paper_state(state)
    print(f"[GOLD/OIL/SILVER][DONE] alerts={len(all_alerts)} | open={len(state['open_trades'])}")
    return all_alerts


if __name__ == "__main__":
    for alert in run_coindcx_paper_bot():
        print(alert)
        print("=" * 40)
