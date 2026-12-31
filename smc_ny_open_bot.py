import os
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Optional
import matplotlib.pyplot as plt
import requests

SCRIPT_NAME = os.path.basename(__file__) if "__file__" in globals() else "smc_ny_open_bot.py"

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
    anchor_high: float
    anchor_low: float
    sweep_extreme: float
    fvg_low: float
    fvg_high: float
    entry: float
    sl: float
    tp_1_2: float
    tp_1_3: float


def fetch_coindcx_candles(pair: str, resolution: str, limit: int = 300) -> List[Candle]:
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
                    candles: List[Candle] = []
                    for row in reversed(raw):
                        ts = datetime.fromtimestamp(int(row["time"]) / 1000, tz=timezone.utc)
                        candles.append(
                            Candle(
                                ts=ts,
                                open=float(row["open"]),
                                high=float(row["high"]),
                                low=float(row["low"]),
                                close=float(row["close"]),
                                volume=float(row.get("volume", 0.0)),
                            )
                        )
                    return candles
        except Exception:
            pass

    # 2) Fallback: OKX public candles (1H / 5m)
    try:
        okx_bar = "1H" if resolution == "1h" else "5m"
        okx_inst = f"{base}-USDT"
        resp = requests.get(
            "https://www.okx.com/api/v5/market/candles",
            params={"instId": okx_inst, "bar": okx_bar, "limit": str(min(limit, 300))},
            headers=headers,
            timeout=15,
        )
        if resp.status_code == 200:
            data = resp.json().get("data") or []
            if data:
                candles: List[Candle] = []
                for row in reversed(data):
                    ts = datetime.fromtimestamp(int(row[0]) / 1000, tz=timezone.utc)
                    candles.append(
                        Candle(
                            ts=ts,
                            open=float(row[1]),
                            high=float(row[2]),
                            low=float(row[3]),
                            close=float(row[4]),
                            volume=float(row[5]),
                        )
                    )
                return candles
    except Exception:
        pass

    # 3) Fallback: KuCoin public candles
    kucoin_type = "1hour" if resolution == "1h" else "5min"
    kucoin_symbol = f"{base}-USDT"
    resp = requests.get(
        "https://api.kucoin.com/api/v1/market/candles",
        params={"type": kucoin_type, "symbol": kucoin_symbol},
        headers=headers,
        timeout=15,
    )
    resp.raise_for_status()
    rows = resp.json().get("data") or []
    candles: List[Candle] = []
    for row in reversed(rows[-limit:]):
        ts = datetime.fromtimestamp(int(row[0]), tz=timezone.utc)
        candles.append(
            Candle(
                ts=ts,
                open=float(row[1]),
                close=float(row[2]),
                high=float(row[3]),
                low=float(row[4]),
                volume=float(row[5]),
            )
        )
    return candles


def get_pre_ny_open_1h_range(candles_1h: List[Candle], ny_open_utc_hour: int = 14) -> Optional[Candle]:
    target_hour = (ny_open_utc_hour - 1) % 24
    candidates = [c for c in candles_1h if c.ts.hour == target_hour]
    return candidates[-1] if candidates else None


def find_latest_fvg(candles_5m: List[Candle], side: str, lookback: int = 20):
    start = max(2, len(candles_5m) - lookback)
    for i in range(len(candles_5m) - 1, start - 1, -1):
        c1, c3 = candles_5m[i - 2], candles_5m[i]
        if side == "LONG" and c3.low > c1.high:
            return (c1.high, c3.low, i)
        if side == "SHORT" and c3.high < c1.low:
            return (c3.high, c1.low, i)
    return None


def detect_mss(candles_5m: List[Candle], side: str, sweep_idx: int, swing_lookback: int = 6) -> Optional[int]:
    if sweep_idx + 2 >= len(candles_5m):
        return None
    window = candles_5m[max(0, sweep_idx - swing_lookback) : sweep_idx]
    if not window:
        return None
    if side == "LONG":
        recent_swing_high = max(c.high for c in window)
        for j in range(sweep_idx + 1, len(candles_5m)):
            if candles_5m[j].close > recent_swing_high:
                return j
    else:
        recent_swing_low = min(c.low for c in window)
        for j in range(sweep_idx + 1, len(candles_5m)):
            if candles_5m[j].close < recent_swing_low:
                return j
    return None


def evaluate_setup(
    symbol: str,
    pair: str,
    candles_1h: List[Candle],
    candles_5m: List[Candle],
    buffer_pct: float = 0.0005,
) -> Optional[Signal]:
    anchor = get_pre_ny_open_1h_range(candles_1h)
    if not anchor or not candles_5m:
        return None

    sweep_side = None
    sweep_idx = None
    sweep_extreme = None

    for i, c in enumerate(candles_5m):
        if c.low < anchor.low and c.close >= anchor.low:
            sweep_side = "LONG"
            sweep_idx = i
            sweep_extreme = c.low
        elif c.high > anchor.high and c.close <= anchor.high:
            sweep_side = "SHORT"
            sweep_idx = i
            sweep_extreme = c.high

    if not sweep_side or sweep_idx is None or sweep_extreme is None:
        return None

    mss_idx = detect_mss(candles_5m, sweep_side, sweep_idx)
    if mss_idx is None:
        return None

    fvg = find_latest_fvg(candles_5m[: mss_idx + 3], sweep_side)
    if not fvg:
        return None

    fvg_low, fvg_high, _ = fvg
    current = candles_5m[-1]
    if not (fvg_low <= current.close <= fvg_high):
        return None

    entry = current.close
    if sweep_side == "LONG":
        sl = sweep_extreme * (1 - buffer_pct)
        risk = entry - sl
        if risk <= 0:
            return None
        tp_1_2 = entry + 2 * risk
        tp_1_3 = entry + 3 * risk
    else:
        sl = sweep_extreme * (1 + buffer_pct)
        risk = sl - entry
        if risk <= 0:
            return None
        tp_1_2 = entry - 2 * risk
        tp_1_3 = entry - 3 * risk

    return Signal(
        symbol=symbol,
        pair=pair,
        side=sweep_side,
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


def format_coin_label(symbol: str) -> str:
    return f"{symbol[:-4]}/{symbol[-4:]}" if symbol.endswith("USDT") else symbol


def build_entry_message(sig: Signal) -> str:
    coin = format_coin_label(sig.symbol)
    return (
        f"📄 Source:\n"
        f"{SCRIPT_NAME}\n"
        f"🚀 NEW 1H SMC PAPER TRADE ENTRY\n"
        f"Coin: {coin} (1h)\n"
        f"Side: {sig.side} | FVG: {sig.fvg_low:.6f} - {sig.fvg_high:.6f}\n"
        f"Entry: {sig.entry:.6f}\n"
        f"Target 1 (T1): {sig.tp_1_2:.6f}\n"
        f"Target 2 (T2): {sig.tp_1_3:.6f}\n"
        f"Stop Loss (SL): {sig.sl:.6f}"
    )


def generate_trade_chart(sig: Signal, candles_5m: List[Candle], out_path: str = "smc_trade_chart.png") -> str:
    recent = candles_5m[-60:]

    plt.style.use("dark_background")
    fig, ax = plt.subplots(figsize=(9, 4.5), dpi=130)

    for i, c in enumerate(recent):
        color = "#26a69a" if c.close >= c.open else "#ef5350"
        ax.plot([i, i], [c.low, c.high], color=color, linewidth=1)
        body_low = min(c.open, c.close)
        body_h = max(abs(c.close - c.open), (c.high - c.low) * 0.05)
        ax.add_patch(plt.Rectangle((i - 0.35, body_low), 0.7, body_h, color=color, alpha=0.9))

    ax.axhline(sig.entry, linestyle="--", linewidth=1.2, label=f"Entry: {sig.entry:.6f}")
    ax.axhline(sig.tp_1_2, linestyle=":", linewidth=1.2, label=f"T1 (1:2): {sig.tp_1_2:.6f}")
    ax.axhline(sig.tp_1_3, linestyle="-.", linewidth=1.2, label=f"T2 (1:3): {sig.tp_1_3:.6f}")
    ax.axhline(sig.sl, linestyle="--", linewidth=1.2, label=f"SL: {sig.sl:.6f}")

    ax.set_title(f"NEW 1H SMC PAPER TRADE ENTRY | {sig.symbol} (1H) - {sig.side}", fontsize=10)
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(out_path)
    plt.close(fig)
    return out_path


def send_telegram_text(text: str) -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN") or DEFAULT_TELEGRAM_BOT_TOKEN
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or DEFAULT_TELEGRAM_CHAT_ID
    if not token or not chat_id:
        return
    resp = requests.post(
        f"https://api.telegram.org/bot{token}/sendMessage",
        json={"chat_id": chat_id, "text": text},
        timeout=15,
    )
    resp.raise_for_status()


def send_telegram_photo(image_path: str, caption: str = "") -> None:
    token = os.getenv("TELEGRAM_BOT_TOKEN") or DEFAULT_TELEGRAM_BOT_TOKEN
    chat_id = os.getenv("TELEGRAM_CHAT_ID") or DEFAULT_TELEGRAM_CHAT_ID
    if not token or not chat_id:
        return
    with open(image_path, "rb") as f:
        resp = requests.post(
            f"https://api.telegram.org/bot{token}/sendPhoto",
            data={"chat_id": chat_id, "caption": caption},
            files={"photo": f},
            timeout=20,
        )
    resp.raise_for_status()


def main():
    found = False
    for symbol, pair in WATCHLIST_PAIRS.items():
        try:
            candles_1h = fetch_coindcx_candles(pair, "1h", limit=120)
            candles_5m = fetch_coindcx_candles(pair, "5m", limit=300)
            sig = evaluate_setup(symbol, pair, candles_1h, candles_5m)
            if not sig:
                continue

            found = True
            msg = build_entry_message(sig)
            chart_path = generate_trade_chart(sig, candles_5m, f"chart_{symbol}.png")
            print(msg)
            send_telegram_text(msg)
            send_telegram_photo(chart_path)
        except Exception as exc:
            print(f"[SKIP] {symbol} ({pair}): {exc}")

    if not found:
        print("Watchlist में किसी भी कॉइन पर वैलिड 1H Sweep + MSS + FVG सेटअप नहीं मिला।")


if __name__ == "__main__":
    main()
