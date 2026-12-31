import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional, Tuple
import matplotlib.pyplot as plt
import requests

SCRIPT_NAME = os.path.basename(__file__) if "__file__" in globals() else "smc_1d_1h_bot.py"
BOT_NAME = os.getenv("BOT_NAME", "SMC 1D/1H Bot")
OWNER_NAME = "हंसराज मेघवाल"

DEFAULT_TELEGRAM_BOT_TOKEN = ""
DEFAULT_TELEGRAM_CHAT_ID = "6292189019"

WATCHLIST_PAIRS: Dict[str, str] = {
    "BTCUSDT": "B-BTC_USDT",
    "ETHUSDT": "B-ETH_USDT",
    "SOLUSDT": "B-SOL_USDT",
    "PAXGUSDT": "B-PAXG_USDT",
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


@dataclass
class Candle:
    ts: datetime
    open: float
    high: float
    low: float
    close: float
    volume: float = 0.0


@dataclass
class Signal:
    symbol: str
    pair: str
    side: str
    anchor_ts: datetime
    anchor_high: float
    anchor_low: float
    sweep_extreme: float
    fvg_low: float
    fvg_high: float
    entry: float
    sl: float
    tp_1_2: float
    tp_1_3: float


def normalize_candles(candles: List[Candle]) -> List[Candle]:
    by_ts: Dict[datetime, Candle] = {c.ts: c for c in candles}
    return [by_ts[ts] for ts in sorted(by_ts.keys())]


def fetch_candles(pair: str, resolution: str, limit: int = 300) -> List[Candle]:
    symbol = pair.replace("B-", "").replace("_", "")
    base = symbol[:-4] if symbol.endswith("USDT") else symbol
    headers = {"User-Agent": "Mozilla/5.0"}

    # 1) CoinDCX public attempts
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
                    return normalize_candles(parsed)[-limit:]
        except Exception:
            pass

    # 2) Fallback: OKX public candles (1D / 1H)
    try:
        okx_bar = "1D" if resolution == "1d" else "1H"
        resp = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": f"{base}-USDT", "bar": okx_bar, "limit": str(min(limit, 300))},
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
                return normalize_candles(parsed)[-limit:]
    except Exception:
        pass

    # 3) Fallback: KuCoin public candles (1day / 1hour)
    kucoin_type = "1day" if resolution == "1d" else "1hour"
    resp = requests.get(
        "https://api.kucoin.com/api/v1/market/candles",
        params={"type": kucoin_type, "symbol": f"{base}-USDT"},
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
    return normalize_candles(parsed)[-limit:]


def get_anchor_1d_range(candles_1d: List[Candle], latest_ts: datetime) -> Optional[Candle]:
    candidates = [c for c in candles_1d if c.ts < latest_ts]
    return candidates[-1] if candidates else None


def find_fvg_after_index(
    candles_1h: List[Candle],
    side: str,
    start_idx: int,
    lookback: int = 20,
) -> Optional[Tuple[float, float, int]]:
    begin = max(start_idx + 2, 2)
    end = len(candles_1h)
    if begin >= end:
        return None
    search_start = max(begin, end - lookback)
    for i in range(end - 1, search_start - 1, -1):
        c1, c3 = candles_1h[i - 2], candles_1h[i]
        if side == "LONG" and c3.low > c1.high:
            return (c1.high, c3.low, i)
        if side == "SHORT" and c3.high < c1.low:
            return (c3.high, c1.low, i)
    return None


def detect_mss(
    candles_1h: List[Candle],
    side: str,
    sweep_idx: int,
    swing_lookback: int = 6,
) -> Optional[int]:
    if sweep_idx + 2 >= len(candles_1h):
        return None
    window = candles_1h[max(0, sweep_idx - swing_lookback) : sweep_idx]
    if not window:
        return None
    if side == "LONG":
        swing_high = max(c.high for c in window)
        for j in range(sweep_idx + 1, len(candles_1h)):
            if candles_1h[j].close > swing_high:
                return j
    else:
        swing_low = min(c.low for c in window)
        for j in range(sweep_idx + 1, len(candles_1h)):
            if candles_1h[j].close < swing_low:
                return j
    return None


def evaluate_setup(
    symbol: str,
    pair: str,
    candles_1d: List[Candle],
    candles_1h: List[Candle],
    buffer_pct: float = 0.0005,
    fvg_tolerance_ratio: float = 0.15,
) -> Optional[Signal]:
    c1d = normalize_candles(candles_1d)
    c1h = normalize_candles(candles_1h)
    if not c1d or not c1h:
        return None

    anchor = get_anchor_1d_range(c1d, c1h[-1].ts)
    if not anchor:
        return None

    post_anchor_indices = [i for i, c in enumerate(c1h) if c.ts > anchor.ts]
    if not post_anchor_indices:
        return None

    for i in reversed(post_anchor_indices):
        c = c1h[i]
        sweep_side: Optional[str] = None
        sweep_extreme: Optional[float] = None

        if c.low < anchor.low and c.close >= anchor.low:
            sweep_side = "LONG"
            sweep_extreme = c.low
        elif c.high > anchor.high and c.close <= anchor.high:
            sweep_side = "SHORT"
            sweep_extreme = c.high

        if not sweep_side or sweep_extreme is None:
            continue

        mss_idx = detect_mss(c1h, sweep_side, i)
        if mss_idx is None:
            continue

        fvg = find_fvg_after_index(c1h, sweep_side, start_idx=mss_idx)
        if not fvg:
            continue

        fvg_low, fvg_high, _ = fvg
        fvg_span = max(fvg_high - fvg_low, 0.0)
        tol = fvg_span * fvg_tolerance_ratio
        current = c1h[-1]

        if not ((fvg_low - tol) <= current.close <= (fvg_high + tol)):
            continue

        entry = current.close
        if sweep_side == "LONG":
            sl = sweep_extreme * (1 - buffer_pct)
            risk = entry - sl
            if risk <= 0:
                continue
            tp_1_2 = entry + 2 * risk
            tp_1_3 = entry + 3 * risk
        else:
            sl = sweep_extreme * (1 + buffer_pct)
            risk = sl - entry
            if risk <= 0:
                continue
            tp_1_2 = entry - 2 * risk
            tp_1_3 = entry - 3 * risk

        return Signal(
            symbol=symbol,
            pair=pair,
            side=sweep_side,
            anchor_ts=anchor.ts,
            anchor_high=anchor.high,
            anchor_low=anchor.low,
            sweep_extreme=sweep_extreme,
            fvg_low=fvg_low,
            fvg_high=fvg_high,
            entry=entry,
            sl=sl,
            tp_1_2=tp_1_2,
            tp_1_3=tp_1_3,
        )

    return None


def format_coin_label(symbol: str) -> str:
    return f"{symbol[:-4]}/{symbol[-4:]}" if symbol.endswith("USDT") else symbol


def build_entry_message(sig: Signal) -> str:
    coin = format_coin_label(sig.symbol)
    return (
        f"🤖 Bot: {BOT_NAME}\n"
        f"👤 User: {OWNER_NAME}\n"
        f"📄 Source: {SCRIPT_NAME}\n"
        f"🚀 NEW 1D/1H SMC PAPER TRADE ENTRY\n"
        f"Coin: {coin} (1h)\n"
        f"Anchor 1D UTC: {sig.anchor_ts.strftime('%Y-%m-%d %H:%M')}\n"
        f"Side: {sig.side} | FVG: {sig.fvg_low:.6f} - {sig.fvg_high:.6f}\n"
        f"Entry: {sig.entry:.6f}\n"
        f"Target 1 (T1): {sig.tp_1_2:.6f}\n"
        f"Target 2 (T2): {sig.tp_1_3:.6f}\n"
        f"Stop Loss (SL): {sig.sl:.6f}"
    )


def generate_trade_chart(sig: Signal, candles_1h: List[Candle], out_path: str = "smc_trade_chart.png") -> str:
    recent = normalize_candles(candles_1h)[-60:]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9.5, 4.8), dpi=130)

    for i, c in enumerate(recent):
        color = "#26a69a" if c.close >= c.open else "#ef5350"
        ax.plot([i, i], [c.low, c.high], color=color, linewidth=1)
        body_low = min(c.open, c.close)
        body_h = max(abs(c.close - c.open), (c.high - c.low) * 0.05)
        ax.add_patch(plt.Rectangle((i - 0.35, body_low), 0.7, body_h, color=color, alpha=0.9))

    ax.axhspan(sig.fvg_low, sig.fvg_high, color="#ffca28", alpha=0.18, label="FVG Zone")
    ax.axhline(sig.entry, linestyle="--", linewidth=1.2, label=f"Entry: {sig.entry:.6f}")
    ax.axhline(sig.tp_1_2, linestyle=":", linewidth=1.2, label=f"T1 (1:2): {sig.tp_1_2:.6f}")
    ax.axhline(sig.tp_1_3, linestyle="-.", linewidth=1.2, label=f"T2 (1:3): {sig.tp_1_3:.6f}")
    ax.axhline(sig.sl, linestyle="--", linewidth=1.2, color="#ef5350", label=f"SL: {sig.sl:.6f}")

    ax.set_title(f"{BOT_NAME} | {sig.symbol} (1H) - {sig.side}", fontsize=10)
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
            with open(image_path, "rb") as f:
                resp = requests.post(
                    f"https://api.telegram.org/bot{token}/sendPhoto",
                    data={"chat_id": chat_id, "caption": text[:1024]},
                    files={"photo": f},
                    timeout=20,
                )
            resp.raise_for_status()
            return
        except Exception:
            pass

    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=15,
    )
    resp.raise_for_status()


def main() -> None:
    found = False
    for symbol, pair in WATCHLIST_PAIRS.items():
        chart_path = f"chart_{symbol}.png"
        try:
            candles_1d = fetch_candles(pair, "1d", limit=120)
            candles_1h = fetch_candles(pair, "1h", limit=300)
            sig = evaluate_setup(symbol, pair, candles_1d, candles_1h)
            if not sig:
                continue

            found = True
            msg = build_entry_message(sig)
            generate_trade_chart(sig, candles_1h, chart_path)
            print(msg)
            send_telegram_alert(msg, chart_path)
        except Exception as exc:
            print(f"[{BOT_NAME}] [SKIP] {symbol} ({pair}): {exc}")
        finally:
            if os.path.exists(chart_path):
                try:
                    os.remove(chart_path)
                except OSError:
                    pass

    if not found:
        print(f"[{BOT_NAME}] Watchlist में किसी भी कॉइन पर वैलिड 1D Sweep + 1H MSS + FVG सेटअप नहीं मिला।")


if __name__ == "__main__":
    main()
