import json
import os
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import requests

SCRIPT_NAME = os.path.basename(__file__) if "__file__" in globals() else "smc_crypto_bot.py"
BOT_NAME = os.getenv("BOT_NAME", "SMC Crypto + Commodities Bot")
OWNER_NAME = "हंसराज मेघवाल"

STATE_FILE = os.getenv("SMC_CRYPTO_STATE_FILE", "smc_crypto_state.json")
PAPER_TRADES_FILE = os.getenv("SMC_CRYPTO_PAPER_FILE", "smc_crypto_paper_trades.json")

CRYPTO_HTF_RESOLUTION = os.getenv("CRYPTO_HTF_RESOLUTION", "4h")
CRYPTO_LTF_RESOLUTION = os.getenv("CRYPTO_LTF_RESOLUTION", "15m")
DROP_FORMING_CANDLE = os.getenv("DROP_FORMING_CANDLE", "true").lower() == "true"
REQUIRE_FVG_CE_ENTRY = os.getenv("REQUIRE_FVG_CE_ENTRY", "true").lower() == "true"
RETRACE_LOOKBACK_15M = int(os.getenv("RETRACE_LOOKBACK_15M", "6"))

DEFAULT_TELEGRAM_BOT_TOKEN = ""
DEFAULT_TELEGRAM_CHAT_ID = "6292189019"

# Crypto watchlist (USDT pairs)
CRYPTO_WATCHLIST_PAIRS: Dict[str, str] = {
    "BTCUSDT": "B-BTC_USDT",
    "ETHUSDT": "B-ETH_USDT",
    "SOLUSDT": "B-SOL_USDT",
    "XRPUSDT": "B-XRP_USDT",
    "BNBUSDT": "B-BNB_USDT",
    "AVAXUSDT": "B-AVAX_USDT",
    "LINKUSDT": "B-LINK_USDT",
    "SUIUSDT": "B-SUI_USDT",
    "DOGEUSDT": "B-DOGE_USDT",
    "ADAUSDT": "B-ADA_USDT",
    "NEARUSDT": "B-NEAR_USDT",
    "APTUSDT": "B-APT_USDT",
    "ARBUSDT": "B-ARB_USDT",
    "LTCUSDT": "B-LTC_USDT",
}

# Added Gold, Silver, Oil + 4-5 extra pairs (Yahoo Finance fallback symbols)
EXTRA_WATCHLIST_PAIRS: Dict[str, str] = {
    "XAUUSDT": "GC=F",       # Gold
    "PAXGUSDT": "B-PAXG_USDT", # Tokenized Gold (CoinDCX/OKX/KuCoin)
    "XAGUSDT": "SI=F",       # Silver
    "OILUSDT": "CL=F",       # Crude Oil (WTI)
    "DOTUSDT": "B-DOT_USDT",   # Extra crypto 1
    "UNIUSDT": "B-UNI_USDT",   # Extra crypto 2
    "ATOMUSDT": "B-ATOM_USDT", # Extra crypto 3
    "TRXUSDT": "B-TRX_USDT",   # Extra crypto 4
}

ALL_WATCHLIST_PAIRS: Dict[str, str] = {
    **CRYPTO_WATCHLIST_PAIRS,
    **EXTRA_WATCHLIST_PAIRS,
}


@dataclass
class Candle:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class Zone:
    kind: str      # OB | FVG
    side: str      # BULLISH | BEARISH
    low: float
    high: float
    mid_50: float
    index: int


@dataclass
class CryptoSignal:
    symbol: str
    pair: str
    htf: str
    ltf: str
    trend: str
    structure_event: str
    confluence: str
    side: str
    zone_low: float
    zone_high: float
    mid_50: float
    retrace_ts: datetime
    entry: float
    sl: float
    tp_1: float
    tp_2: float
    ts: datetime

    @property
    def dedup_key(self) -> str:
        return (
            f"{self.symbol}:{self.htf}:{self.ltf}:{self.side}:"
            f"{self.structure_event}:{self.confluence}:"
            f"{round(self.zone_low, 6)}:{round(self.zone_high, 6)}"
        )


@dataclass
class PaperTrade:
    trade_id: str
    symbol: str
    side: str
    confluence: str
    entry: float
    sl: float
    tp_1: float
    tp_2: float
    status: str  # OPEN | T1_HIT | SEALED_T2 | SEALED_SL
    opened_at: str
    updated_at: str


def normalize_candles(candles: List[Candle]) -> List[Candle]:
    by_ts: Dict[datetime, Candle] = {c.ts: c for c in candles}
    return [by_ts[ts] for ts in sorted(by_ts.keys())]


def drop_forming_if_needed(candles: List[Candle], resolution: str) -> List[Candle]:
    if not DROP_FORMING_CANDLE or len(candles) < 3:
        return candles
    sec_map = {"15m": 900, "1h": 3600, "4h": 14400, "1d": 86400}
    period = sec_map.get(resolution, 900)
    now_ts = datetime.now(timezone.utc).timestamp()
    if (candles[-1].ts.timestamp() + period) > now_ts:
        return candles[:-1]
    return candles


def fetch_yahoo_candles(yf_symbol: str, resolution: str, limit: int = 300) -> List[Candle]:
    interval_map = {"15m": "15m", "1h": "60m", "4h": "60m", "1d": "1d"}
    range_map = {"15m": "10d", "1h": "30d", "4h": "60d", "1d": "180d"}
    interval = interval_map.get(resolution, "60m")
    rng = range_map.get(resolution, "60d")
    headers = {"User-Agent": "Mozilla/5.0"}

    resp = requests.get(
        f"https://query1.finance.yahoo.com/v8/finance/chart/{yf_symbol}",
        params={"interval": interval, "range": rng},
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    result = ((resp.json().get("chart") or {}).get("result") or [None])[0]
    if not result:
        return []
    timestamps = result.get("timestamp") or []
    quote = ((result.get("indicators") or {}).get("quote") or [{}])[0]
    opens = quote.get("open") or []
    highs = quote.get("high") or []
    lows = quote.get("low") or []
    closes = quote.get("close") or []
    vols = quote.get("volume") or []

    parsed: List[Candle] = []
    for ts, o, h, l, c, v in zip(timestamps, opens, highs, lows, closes, vols):
        if None in (ts, o, h, l, c):
            continue
        parsed.append(
            Candle(
                ts=datetime.fromtimestamp(int(ts), tz=timezone.utc),
                open=float(o),
                high=float(h),
                low=float(l),
                close=float(c),
                volume=float(v or 0.0),
            )
        )
    norm = normalize_candles(parsed)
    if resolution == "4h" and len(norm) >= 4:
        grouped: List[Candle] = []
        for i in range(0, len(norm) - 3, 4):
            chunk = norm[i : i + 4]
            grouped.append(
                Candle(
                    ts=chunk[0].ts,
                    open=chunk[0].open,
                    high=max(x.high for x in chunk),
                    low=min(x.low for x in chunk),
                    close=chunk[-1].close,
                    volume=sum(x.volume for x in chunk),
                )
            )
        norm = grouped
    return drop_forming_if_needed(norm[-limit:], resolution)


def fetch_crypto_candles(pair: str, resolution: str, limit: int = 300) -> List[Candle]:
    if pair.endswith("=F"):
        return fetch_yahoo_candles(pair, resolution, limit=limit)

    symbol = pair.replace("B-", "").replace("_", "")
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    headers = {"User-Agent": "Mozilla/5.0"}

    coindcx_attempts = [
        ("https://public.coindcx.com/market_data/candles", {"pair": pair, "resolution": resolution, "limit": limit}),
        ("https://public.coindcx.com/market_data/candlesticks", {"pair": symbol, "resolution": resolution, "limit": limit}),
    ]
    for url, params in coindcx_attempts:
        try:
            resp = requests.get(url, params=params, headers=headers, timeout=15)
            if resp.status_code == 200:
                raw = resp.json()
                if isinstance(raw, list) and raw:
                    parsed = [
                        Candle(
                            ts=datetime.fromtimestamp(int(row["time"]) / 1000, tz=timezone.utc),
                            open=float(row["open"]),
                            high=float(row["high"]),
                            low=float(row["low"]),
                            close=float(row["close"]),
                            volume=float(row.get("volume", 0.0)),
                        )
                        for row in raw
                    ]
                    return drop_forming_if_needed(normalize_candles(parsed)[-limit:], resolution)
        except Exception:
            pass

    try:
        okx_map = {"4h": "4H", "1h": "1H", "15m": "15m", "1d": "1D"}
        resp = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": f"{base}-USDT", "bar": okx_map.get(resolution, "4H"), "limit": str(min(limit, 300))},
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json().get("data") or []
            if data:
                parsed = [
                    Candle(
                        ts=datetime.fromtimestamp(int(row[0]) / 1000, tz=timezone.utc),
                        open=float(row[1]),
                        high=float(row[2]),
                        low=float(row[3]),
                        close=float(row[4]),
                        volume=float(row[5]),
                    )
                    for row in data
                ]
                return drop_forming_if_needed(normalize_candles(parsed)[-limit:], resolution)
    except Exception:
        pass

    kucoin_map = {"4h": "4hour", "1h": "1hour", "15m": "15min", "1d": "1day"}
    resp = requests.get(
        "https://api.kucoin.com/api/v1/market/candles",
        params={"type": kucoin_map.get(resolution, "4hour"), "symbol": f"{base}-USDT"},
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    rows = resp.json().get("data") or []
    parsed = [
        Candle(
            ts=datetime.fromtimestamp(int(row[0]), tz=timezone.utc),
            open=float(row[1]),
            close=float(row[2]),
            high=float(row[3]),
            low=float(row[4]),
            volume=float(row[5]),
        )
        for row in rows
    ]
    return drop_forming_if_needed(normalize_candles(parsed)[-limit:], resolution)


def detect_structure_and_event(candles: List[Candle], lookback: int = 3) -> Tuple[str, str]:
    highs: List[Tuple[int, float]] = []
    lows: List[Tuple[int, float]] = []
    n = len(candles)
    for i in range(lookback, n - lookback):
        window = candles[i - lookback : i + lookback + 1]
        if candles[i].high == max(c.high for c in window):
            highs.append((i, candles[i].high))
        if candles[i].low == min(c.low for c in window):
            lows.append((i, candles[i].low))

    if len(highs) < 2 or len(lows) < 2:
        return ("SIDEWAYS", "NONE")

    last_h, prev_h = highs[-1][1], highs[-2][1]
    last_l, prev_l = lows[-1][1], lows[-2][1]
    last_close = candles[-1].close

    if last_h > prev_h and last_l > prev_l:
        return ("BULLISH", "BOS" if last_close >= prev_h else "NONE")
    if last_h < prev_h and last_l < prev_l:
        return ("BEARISH", "BOS" if last_close <= prev_l else "NONE")
    if last_close > highs[-1][1]:
        return ("BULLISH", "CHOCH")
    if last_close < lows[-1][1]:
        return ("BEARISH", "CHOCH")
    return ("SIDEWAYS", "NONE")


def is_zone_mitigated(candles: List[Candle], start_idx: int, side: str, low: float, high: float) -> bool:
    for c in candles[start_idx + 1 :]:
        if side == "LONG" and c.close < low:
            return True
        if side == "SHORT" and c.close > high:
            return True
    return False


def extract_4h_zones(candles: List[Candle], side: str, lookback: int = 30) -> List[Zone]:
    zones: List[Zone] = []
    if len(candles) < 15:
        return zones

    start = max(2, len(candles) - lookback)

    for i in range(len(candles) - 1, start - 1, -1):
        c1, c3 = candles[i - 2], candles[i]
        if side == "LONG" and c3.low > c1.high:
            if not is_zone_mitigated(candles, i, "LONG", c1.high, c3.low):
                zones.append(Zone("FVG", "BULLISH", c1.high, c3.low, (c1.high + c3.low) / 2.0, i))
                break
        if side == "SHORT" and c3.high < c1.low:
            if not is_zone_mitigated(candles, i, "SHORT", c3.high, c1.low):
                zones.append(Zone("FVG", "BEARISH", c3.high, c1.low, (c3.high + c1.low) / 2.0, i))
                break

    ranges = [max(c.high - c.low, 1e-9) for c in candles]
    for i in range(len(candles) - 2, start, -1):
        avg_range = sum(ranges[max(0, i - 10) : i]) / max(1, min(10, i))
        imp = candles[i]
        prev = candles[i - 1]
        if (imp.high - imp.low) >= 1.8 * avg_range:
            if side == "LONG" and imp.close > imp.open and prev.close < prev.open:
                if not is_zone_mitigated(candles, i, "LONG", prev.low, prev.high):
                    zones.append(Zone("OB", "BULLISH", prev.low, prev.high, (prev.low + prev.high) / 2.0, i - 1))
                    break
            if side == "SHORT" and imp.close < imp.open and prev.close > prev.open:
                if not is_zone_mitigated(candles, i, "SHORT", prev.low, prev.high):
                    zones.append(Zone("OB", "BEARISH", prev.low, prev.high, (prev.low + prev.high) / 2.0, i - 1))
                    break

    return zones


def has_liquidity_sweep(candles: List[Candle], side: str, lookback: int = 20) -> bool:
    if len(candles) < lookback + 2:
        return False
    prev_window = candles[-(lookback + 1) : -1]
    last = candles[-1]
    if side == "LONG":
        prev_low = min(c.low for c in prev_window)
        return last.low < prev_low and last.close > prev_low
    prev_high = max(c.high for c in prev_window)
    return last.high > prev_high and last.close < prev_high


def find_15m_retrace_candle(candles_15m: List[Candle], zone: Zone) -> Optional[Candle]:
    if len(candles_15m) < RETRACE_LOOKBACK_15M + 1:
        return None
    window = candles_15m[-(RETRACE_LOOKBACK_15M + 1) : -1]
    for c in reversed(window):
        if c.low <= zone.high and c.high >= zone.low:
            return c
    return None


def has_confirmation_candle(candles: List[Candle], side: str) -> bool:
    if len(candles) < 2:
        return False
    last = candles[-1]
    if side == "LONG":
        return last.close > last.open and last.close >= candles[-2].open
    return last.close < last.open and last.close <= candles[-2].open


def is_valid_zone_entry(side: str, entry: float, zone: Zone) -> bool:
    if not (zone.low <= entry <= zone.high):
        return False
    if zone.kind != "FVG" or not REQUIRE_FVG_CE_ENTRY:
        return True
    return (entry <= zone.mid_50) if side == "LONG" else (entry >= zone.mid_50)


def evaluate_crypto_smc(
    symbol: str,
    pair: str,
    htf_candles: List[Candle],
    ltf_candles: List[Candle],
    htf_res: str,
    ltf_res: str,
    buffer_pct: float = 0.001,
) -> Optional[CryptoSignal]:
    htf = normalize_candles(htf_candles)
    ltf = normalize_candles(ltf_candles)
    trend, event = detect_structure_and_event(htf)
    if trend == "SIDEWAYS" or event == "NONE":
        return None

    side = "LONG" if trend == "BULLISH" else "SHORT"
    if not has_confirmation_candle(ltf, side):
        return None

    entry = ltf[-1].close
    sweep = has_liquidity_sweep(htf, side)
    zones = extract_4h_zones(htf, side)

    for zone in zones:
        retrace_candle = find_15m_retrace_candle(ltf, zone)
        if not retrace_candle:
            continue
        if not is_valid_zone_entry(side, entry, zone):
            continue

        if side == "LONG":
            sl = zone.low * (1 - buffer_pct)
            risk = entry - sl
            if risk <= 0:
                continue
            tp_1, tp_2 = entry + 2 * risk, entry + 3 * risk
        else:
            sl = zone.high * (1 + buffer_pct)
            risk = sl - entry
            if risk <= 0:
                continue
            tp_1, tp_2 = entry - 2 * risk, entry - 3 * risk

        confluence = f"LIQUIDITY_SWEEP_{zone.kind}" if sweep else zone.kind
        return CryptoSignal(
            symbol=symbol,
            pair=pair,
            htf=htf_res,
            ltf=ltf_res,
            trend=trend,
            structure_event=event,
            confluence=confluence,
            side=side,
            zone_low=zone.low,
            zone_high=zone.high,
            mid_50=zone.mid_50,
            retrace_ts=retrace_candle.ts,
            entry=entry,
            sl=sl,
            tp_1=tp_1,
            tp_2=tp_2,
            ts=ltf[-1].ts,
        )

    return None


def load_json_dict(path: str) -> Dict:
    if not os.path.exists(path):
        return {}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except Exception:
        return {}


def save_json_dict(path: str, data: Dict) -> None:
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def build_entry_message(sig: CryptoSignal) -> str:
    return (
        f"🤖 Bot: {BOT_NAME}\n"
        f"👤 User: {OWNER_NAME}\n"
        f"📄 Source: {SCRIPT_NAME}\n"
        f"📊 {sig.trend} {sig.structure_event} + {sig.confluence}\n"
        f"Asset: {sig.symbol} ({sig.htf}/{sig.ltf})\n"
        f"Side: {sig.side} | Zone: {sig.zone_low:.6f} - {sig.zone_high:.6f} (50%: {sig.mid_50:.6f})\n"
        f"15m Retrace UTC: {sig.retrace_ts.strftime('%Y-%m-%d %H:%M')}\n"
        f"Entry: {sig.entry:.6f}\n"
        f"SL (Assumed): {sig.sl:.6f}\n"
        f"TP1 (Assumed 1:2): {sig.tp_1:.6f}\n"
        f"TP2 (Assumed 1:3): {sig.tp_2:.6f}"
    )


def generate_trade_chart(sig: CryptoSignal, candles: List[Candle], out_path: str) -> str:
    recent = normalize_candles(candles)[-60:]
    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=130)
    for i, c in enumerate(recent):
        color = "#26a69a" if c.close >= c.open else "#ef5350"
        ax.plot([i, i], [c.low, c.high], color=color, linewidth=1)
        body_low = min(c.open, c.close)
        body_h = max(abs(c.close - c.open), (c.high - c.low) * 0.05)
        ax.add_patch(plt.Rectangle((i - 0.35, body_low), 0.7, body_h, color=color, alpha=0.9))
    ax.axhspan(sig.zone_low, sig.zone_high, color="#ffca28", alpha=0.18, label="OB / FVG Zone")
    ax.axhline(sig.mid_50, linestyle=":", linewidth=1.0, color="#ffca28", label=f"50% CE: {sig.mid_50:.6f}")
    ax.axhline(sig.entry, linestyle="--", linewidth=1.2, label=f"Entry: {sig.entry:.6f}")
    ax.axhline(sig.tp_1, linestyle=":", linewidth=1.2, label=f"TP1: {sig.tp_1:.6f}")
    ax.axhline(sig.tp_2, linestyle="-.", linewidth=1.2, label=f"TP2: {sig.tp_2:.6f}")
    ax.axhline(sig.sl, linestyle="--", linewidth=1.2, color="#ef5350", label=f"SL: {sig.sl:.6f}")
    ax.set_title(f"{BOT_NAME} | {sig.symbol} ({sig.htf}/{sig.ltf}) | {sig.structure_event} + {sig.confluence}", fontsize=9.5)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def send_telegram_alert(text: str, image_path: Optional[str] = None) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN") or DEFAULT_TELEGRAM_BOT_TOKEN
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or DEFAULT_TELEGRAM_CHAT_ID
    if not token or not chat_id:
        return
    if image_path and os.path.exists(image_path):
        try:
            caption = text[:1024]
            with open(image_path, "rb") as f:
                resp = requests.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": caption},
                    files={"photo": f},
                    timeout=20,
                )
            resp.raise_for_status()
            if len(text) > 1024:
                requests.post(
                    f"https://api.telegram.org/bot{token}/sendMessage",
                    json={"chat_id": chat_id, "text": text[1024:]},
                    timeout=15,
                )
            return
        except Exception:
            pass
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=15,
    )
    resp.raise_for_status()


def process_paper_trades(trades: Dict[str, Dict], latest_candles: Dict[str, List[Candle]]) -> None:
    now_iso = datetime.now(timezone.utc).isoformat()
    for tid, t in trades.items():
        status = t.get("status")
        if status in ("SEALED_T2", "SEALED_SL"):
            continue
        candles = latest_candles.get(t["symbol"])
        if not candles:
            continue
        last = candles[-1]
        side = t["side"]
        if side == "LONG":
            if last.low <= t["sl"]:
                t["status"] = "SEALED_SL"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🛑 [{BOT_NAME}] {t['symbol']} LONG SEALED_SL @ {t['sl']:.6f}")
            elif last.high >= t["tp_2"]:
                t["status"] = "SEALED_T2"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🏆 [{BOT_NAME}] {t['symbol']} LONG SEALED_T2 @ {t['tp_2']:.6f}")
            elif status == "OPEN" and last.high >= t["tp_1"]:
                t["status"] = "T1_HIT"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🎯 [{BOT_NAME}] {t['symbol']} LONG T1_HIT @ {t['tp_1']:.6f}")
        else:
            if last.high >= t["sl"]:
                t["status"] = "SEALED_SL"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🛑 [{BOT_NAME}] {t['symbol']} SHORT SEALED_SL @ {t['sl']:.6f}")
            elif last.low <= t["tp_2"]:
                t["status"] = "SEALED_T2"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🏆 [{BOT_NAME}] {t['symbol']} SHORT SEALED_T2 @ {t['tp_2']:.6f}")
            elif status == "OPEN" and last.low <= t["tp_1"]:
                t["status"] = "T1_HIT"
                t["updated_at"] = now_iso
                send_telegram_alert(f"🎯 [{BOT_NAME}] {t['symbol']} SHORT T1_HIT @ {t['tp_1']:.6f}")


def main() -> None:
    state = load_json_dict(STATE_FILE)
    paper_trades = load_json_dict(PAPER_TRADES_FILE)
    latest_ltf: Dict[str, List[Candle]] = {}
    found = False

    for symbol, pair in ALL_WATCHLIST_PAIRS.items():
        chart_path = f"chart_{symbol}.png"
        try:
            htf = fetch_crypto_candles(pair, CRYPTO_HTF_RESOLUTION, limit=250)
            ltf = fetch_crypto_candles(pair, CRYPTO_LTF_RESOLUTION, limit=200)
            if not htf or not ltf:
                continue
            latest_ltf[symbol] = ltf

            sig = evaluate_crypto_smc(symbol, pair, htf, ltf, CRYPTO_HTF_RESOLUTION, CRYPTO_LTF_RESOLUTION)
            if not sig or sig.dedup_key in state:
                continue

            found = True
            msg = build_entry_message(sig)
            generate_trade_chart(sig, ltf, chart_path)
            print(msg)
            send_telegram_alert(msg, chart_path)

            now_iso = datetime.now(timezone.utc).isoformat()
            state[sig.dedup_key] = now_iso
            trade_id = f"{symbol}_{int(sig.ts.timestamp())}"
            if trade_id not in paper_trades:
                pt = PaperTrade(
                    trade_id=trade_id,
                    symbol=symbol,
                    side=sig.side,
                    confluence=sig.confluence,
                    entry=sig.entry,
                    sl=sig.sl,
                    tp_1=sig.tp_1,
                    tp_2=sig.tp_2,
                    status="OPEN",
                    opened_at=now_iso,
                    updated_at=now_iso,
                )
                paper_trades[trade_id] = asdict(pt)
        except Exception as exc:
            print(f"[{BOT_NAME}] [SKIP] {symbol} ({pair}): {exc}")
        finally:
            if os.path.exists(chart_path):
                try:
                    os.remove(chart_path)
                except OSError:
                    pass

    process_paper_trades(paper_trades, latest_ltf)
    save_json_dict(STATE_FILE, state)
    save_json_dict(PAPER_TRADES_FILE, paper_trades)

    if not found:
        print(f"[{BOT_NAME}] Watchlist में कोई नया वैलिड Structure + OB/FVG सेटअप नहीं मिला।")


if __name__ == "__main__":
    main()
