import csv
import json
import os
from datetime import datetime, timezone
import ccxt
import matplotlib.pyplot as plt
import pandas as pd
import requests

# 1. कॉन्फ़िगरेशन (1h + 5 कॉइन्स + 2.5 स्पैक फिल्टर + 8x + 1:3)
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
PAPER_STATE_FILE = "paper_trades_1h_1to3.json"
PAPER_LOG_CSV = "paper_trades_1h_1to3_log.csv"

TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "YOUR_TELEGRAM_BOT_TOKEN")
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "YOUR_TELEGRAM_CHAT_ID")


# 2. एक्सचेंज कनेक्शन (KuCoin-Spot via ccxt)
def init_exchanges() -> list[tuple[str, ccxt.Exchange]]:
    exchanges = []
    configs = [
        ("KuCoin-Spot", ccxt.kucoin({"enableRateLimit": True})),
    ]
    for label, ex in configs:
        try:
            ex.load_markets()
            exchanges.append((label, ex))
            print(f"[Connected] {label} ({len(ex.markets)} markets)")
        except Exception as exc:
            print(f"[Connection warning] {label}: {exc}")
    return exchanges


def fetch_symbol_ohlcv(symbol: str, exchanges: list[tuple[str, ccxt.Exchange]]):
    for label, ex in exchanges:
        candidates = [symbol, f"{symbol}:USDT"]
        for candidate in candidates:
            if candidate in ex.markets:
                try:
                    ohlcv = ex.fetch_ohlcv(candidate, timeframe=TIMEFRAME, limit=120)
                    if ohlcv and len(ohlcv) >= 30:
                        return ohlcv, label
                except Exception as exc:
                    print(f"[Fetch Retry] {candidate} on {label}: {exc}")
    return None, None


# 3. इंडिकेटर्स (9 EMA, 20 EMA, BB 20, 2.0)
def calculate_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["ema_9"] = df["close"].ewm(span=EMA_FAST, adjust=False).mean()
    df["ema_20"] = df["close"].ewm(span=EMA_SLOW, adjust=False).mean()

    df["bb_mid"] = df["close"].rolling(window=BB_PERIOD).mean()
    df["bb_std"] = df["close"].rolling(window=BB_PERIOD).std()
    df["bb_upper"] = df["bb_mid"] + (BB_STD * df["bb_std"])
    df["bb_lower"] = df["bb_mid"] - (BB_STD * df["bb_std"])
    return df


# 4. स्पैक फिल्टर (2.5)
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

    if is_spike_candle(c, SPIKE_WICK_RATIO) or is_spike_candle(prev, SPIKE_WICK_RATIO):
        return None

    # LONG सेटअप
    long_ema_ok = (
        c["ema_9"] > c["ema_20"]
        and c["close"] > c["ema_9"]
        and c["close"] > c["ema_20"]
    )
    long_pullback_or_break = (
        prev["low"] <= prev["ema_20"] * 1.003 or c["low"] <= c["ema_9"]
    ) and c["close"] > prev["high"] * 0.998

    if long_ema_ok and long_pullback_or_break:
        entry = float(c["close"])
        swing_low = float(df["low"].iloc[-6:-1].min())
        sl = min(swing_low * 0.998, entry - abs(entry - swing_low) * 0.5)
        if sl >= entry:
            sl = entry * 0.99

        risk = entry - sl
        if risk <= 0:
            return None

        return {
            "side": "LONG",
            "mode": "1h EMA9-20 Pullback/Breakout",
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
        prev["high"] >= prev["ema_20"] * 0.997 or c["high"] >= c["ema_9"]
    ) and c["close"] < prev["low"] * 1.002

    if short_ema_ok and short_pullback_or_break:
        entry = float(c["close"])
        swing_high = float(df["high"].iloc[-6:-1].max())
        sl = max(swing_high * 1.002, entry + abs(swing_high - entry) * 0.5)
        if sl <= entry:
            sl = entry * 1.01

        risk = sl - entry
        if risk <= 0:
            return None

        return {
            "side": "SHORT",
            "mode": "1h EMA9-20 Pullback/Breakdown",
            "candle_time": str(c["timestamp"]),
            "entry": entry,
            "sl": sl,
            "t1": entry - (risk * RR_T1),
            "t2": entry - (risk * RR_T2),
            "ema_9": float(c["ema_9"]),
            "ema_20": float(c["ema_20"]),
        }

    return None


# 5. स्टेट, पेपर ट्रेडिंग, चार्ट और Telegram नोटिफिकेशन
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


def load_paper_trades() -> list[dict]:
    if os.path.exists(PAPER_STATE_FILE):
        try:
            with open(PAPER_STATE_FILE, "r", encoding="utf-8") as f:
                data = json.load(f)
                return data if isinstance(data, list) else []
        except Exception:
            return []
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


def send_telegram_chart(
    symbol: str,
    df: pd.DataFrame,
    entry: float,
    sl: float,
    t1: float,
    t2: float,
    title_text: str,
    caption: str,
    stamp_status: str | None = None,  # "PASS", "FAIL", या None
) -> None:
    if "YOUR_TELEGRAM" in TELEGRAM_BOT_TOKEN or "YOUR_TELEGRAM" in TELEGRAM_CHAT_ID:
        print(f"[Telegram Chart Preview] {title_text} | Stamp={stamp_status}\n{caption}\n{'-' * 40}")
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

    ax.axhline(y=entry, color="#2196f3", linestyle="-", linewidth=1.3, label=f"Entry: {format_price(entry)}")
    ax.axhline(y=sl, color="#f44336", linestyle="--", linewidth=1.3, label=f"SL: {format_price(sl)}")
    ax.axhline(y=t1, color="#81c784", linestyle=":", linewidth=1.3, label=f"T1 (1:1): {format_price(t1)}")
    ax.axhline(y=t2, color="#00e676", linestyle="-.", linewidth=1.5, label=f"T2 (1:3): {format_price(t2)}")

    ax.set_title(
        f"🔱 हंसराज मेघवाल 🔱 | {symbol} ({TIMEFRAME})\n{title_text}",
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
    chart_path = f"chart_{symbol.replace('/', '_')}.png"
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
        print(f"चार्ट भेजने में त्रुटि: {exc}")
    finally:
        if os.path.exists(chart_path):
            try:
                os.remove(chart_path)
            except Exception:
                pass


def format_alert(symbol: str, sig: dict, source_label: str) -> str:
    if sig["side"] == "LONG":
        direction_text = f"🟢 LONG ({sig['mode']})"
        trail_text = f"Close below 20 EMA ({format_price(sig['ema_20'])})"
    else:
        direction_text = f"🔴 SHORT ({sig['mode']})"
        trail_text = f"Close beyond 20 EMA ({format_price(sig['ema_20'])})"

    return (
        f"🔱 हंसराज मेघवाल 🔱\n"
        f"🏦 1H BB(20,2) + 9/20 EMA TRADING ALERT\n"
        f"🪙 Coin Pair: {symbol} ({source_label})\n"
        f"⏱ Timeframe: 1H | Leverage: {LEVERAGE}x\n"
        f"🧭 Direction: {direction_text}\n"
        f"🕯 Candle: {sig['candle_time']}\n"
        f"📉 EMA Levels:\n"
        f"• 9 EMA: {format_price(sig['ema_9'])}\n"
        f"• 20 EMA: {format_price(sig['ema_20'])}\n"
        f"🎯 Entry Price: {format_price(sig['entry'])}\n"
        f"🛑 Stop Loss: {format_price(sig['sl'])}\n"
        f"💰 Take Profit Targets:\n"
        f"• Target 1 (1:1): {format_price(sig['t1'])}\n"
        f"• Target 2 (1:3): {format_price(sig['t2'])}\n"
        f"🛡️ Trail/Exit Rule: {trail_text}"
    )


def open_paper_trade(symbol: str, sig: dict, source_label: str, df: pd.DataFrame) -> None:
    trades = load_paper_trades()
    for t in trades:
        if t.get("status") == "OPEN" and t.get("symbol") == symbol and t.get("side") == sig["side"]:
            return

    trade_id = f"{symbol}_{sig['side']}_{sig['candle_time']}"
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
        f"🔱 हंसराज मेघवाल 🔱\n"
        f"🏦 PAPER TRADE OPENED ({LEVERAGE}x)\n"
        f"🪙 Pair: {symbol} ({source_label}) | Side: {trade['side']}\n"
        f"🎯 Entry: {format_price(trade['entry'])}\n"
        f"🛑 SL: {format_price(trade['sl'])}\n"
        f"✅ T1 (1:1): {format_price(trade['t1'])}\n"
        f"🚀 T2 (1:3): {format_price(trade['t2'])}"
    )
    print(f"[Paper Open] {trade_id}")
    send_telegram_chart(
        symbol=symbol,
        df=df,
        entry=trade["entry"],
        sl=trade["sl"],
        t1=trade["t1"],
        t2=trade["t2"],
        title_text=f"PAPER TRADE OPENED ({trade['side']})",
        caption=caption,
        stamp_status=None,
    )


def process_paper_trades(
    latest_candles: dict[str, dict],
    latest_dfs: dict[str, pd.DataFrame],
) -> None:
    trades = load_paper_trades()
    changed = False

    for t in trades:
        if t.get("status") != "OPEN":
            continue

        symbol = t.get("symbol")
        candle = latest_candles.get(symbol)
        df = latest_dfs.get(symbol)
        if not candle or df is None:
            continue

        high_p = float(candle["high"])
        low_p = float(candle["low"])
        side = t.get("side")
        entry = float(t["entry"])
        sl = float(t["sl"])
        t1 = float(t["t1"])
        t2 = float(t["t2"])

        if side == "LONG":
            if high_p >= t2:
                t["status"] = "CLOSED"
                t["exit_price"] = t2
                t["result"] = "TARGET 2 HIT (1:3) — PASSED"
                t["rr_achieved"] = f"+{RR_T2}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE COMPLETED — TARGET 2 (1:3) HIT 🎉\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} → Exit: {format_price(t2)}\n"
                    f"📈 Result: +1:{RR_T2} Target Completed | Status: PASSED"
                )
                print(f"[Paper Closed - T2 PASS] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 2 (1:3) HIT — LONG",
                    caption=caption,
                    stamp_status="PASS",
                )
                continue

            if not t.get("t1_hit") and high_p >= t1:
                t["t1_hit"] = True
                changed = True
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE UPDATE — TARGET 1 (1:1) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} | T1: {format_price(t1)}\n"
                    f"🚀 Next T2 (1:3): {format_price(t2)} | SL: {format_price(sl)}"
                )
                print(f"[Paper T1 Hit] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 1 (1:1) HIT — LONG",
                    caption=caption,
                    stamp_status=None,
                )

            if low_p <= sl:
                t["status"] = "CLOSED"
                t["exit_price"] = sl
                t["result"] = "STOP LOSS HIT — FAILED"
                t["rr_achieved"] = f"-{RR_T1}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE COMPLETED — STOP LOSS HIT 🛑\n"
                    f"🪙 Pair: {symbol} | Side: LONG ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} → Exit: {format_price(sl)}\n"
                    f"📉 Result: Stop Loss Hit | Status: FAILED"
                )
                print(f"[Paper Closed - SL FAIL] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="STOP LOSS HIT — LONG",
                    caption=caption,
                    stamp_status="FAIL",
                )

        elif side == "SHORT":
            if low_p <= t2:
                t["status"] = "CLOSED"
                t["exit_price"] = t2
                t["result"] = "TARGET 2 HIT (1:3) — PASSED"
                t["rr_achieved"] = f"+{RR_T2}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE COMPLETED — TARGET 2 (1:3) HIT 🎉\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} → Exit: {format_price(t2)}\n"
                    f"📈 Result: +1:{RR_T2} Target Completed | Status: PASSED"
                )
                print(f"[Paper Closed - T2 PASS] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 2 (1:3) HIT — SHORT",
                    caption=caption,
                    stamp_status="PASS",
                )
                continue

            if not t.get("t1_hit") and low_p <= t1:
                t["t1_hit"] = True
                changed = True
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE UPDATE — TARGET 1 (1:1) HIT ✅\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} | T1: {format_price(t1)}\n"
                    f"🚀 Next T2 (1:3): {format_price(t2)} | SL: {format_price(sl)}"
                )
                print(f"[Paper T1 Hit] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="TARGET 1 (1:1) HIT — SHORT",
                    caption=caption,
                    stamp_status=None,
                )

            if high_p >= sl:
                t["status"] = "CLOSED"
                t["exit_price"] = sl
                t["result"] = "STOP LOSS HIT — FAILED"
                t["rr_achieved"] = f"-{RR_T1}"
                t["closed_at"] = datetime.now(timezone.utc).isoformat()
                changed = True
                append_paper_trade_csv(t)
                caption = (
                    f"🔱 हंसराज मेघवाल 🔱\n"
                    f"🏦 PAPER TRADE COMPLETED — STOP LOSS HIT 🛑\n"
                    f"🪙 Pair: {symbol} | Side: SHORT ({LEVERAGE}x)\n"
                    f"🎯 Entry: {format_price(entry)} → Exit: {format_price(sl)}\n"
                    f"📉 Result: Stop Loss Hit | Status: FAILED"
                )
                print(f"[Paper Closed - SL FAIL] {t['trade_id']}")
                send_telegram_chart(
                    symbol=symbol,
                    df=df,
                    entry=entry,
                    sl=sl,
                    t1=t1,
                    t2=t2,
                    title_text="STOP LOSS HIT — SHORT",
                    caption=caption,
                    stamp_status="FAIL",
                )

    if changed:
        save_paper_trades(trades)


# 6. मुख्य रन लूप
def run_bot_once() -> None:
    exchanges = init_exchanges()
    if not exchanges:
        raise RuntimeError("KuCoin-Spot से कनेक्शन नहीं बन सका")

    state = load_state()
    fetched_count = 0
    latest_candles: dict[str, dict] = {}
    latest_dfs: dict[str, pd.DataFrame] = {}

    for symbol in SYMBOLS:
        try:
            ohlcv, source_label = fetch_symbol_ohlcv(symbol, exchanges)
            if not ohlcv:
                print(f"[Not Available] {symbol} (KuCoin-Spot पर उपलब्ध नहीं)")
                continue

            fetched_count += 1
            df = pd.DataFrame(ohlcv, columns=["ts", "open", "high", "low", "close", "volume"])
            df["timestamp"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
            df = calculate_indicators(df)

            latest_closed = df.iloc[-2]
            latest_candles[symbol] = {
                "high": float(latest_closed["high"]),
                "low": float(latest_closed["low"]),
                "close": float(latest_closed["close"]),
            }
            latest_dfs[symbol] = df

            sig = evaluate_signal(df)

            if sig:
                signal_key = f"{symbol}_{sig['side']}_{sig['candle_time']}"
                if state.get(symbol) != signal_key:
                    msg = format_alert(symbol, sig, source_label)
                    send_telegram_message(msg)
                    open_paper_trade(symbol, sig, source_label, df)
                    state[symbol] = signal_key
                    save_state(state)
                    print(f"[Alert Sent] {signal_key} via {source_label}")
                else:
                    print(f"[Skip Duplicate] {signal_key}")
            else:
                print(f"[No Signal] {symbol} ({TIMEFRAME}) ({source_label})")

        except Exception as exc:
            print(f"[Error] {symbol}: {exc}")

    process_paper_trades(latest_candles, latest_dfs)

    if fetched_count == 0:
        raise RuntimeError("किसी भी पेयर के लिए OHLCV डेटा प्राप्त नहीं हो सका")


if __name__ == "__main__":
    print("1H BB(20,2) + 9/20 EMA (5 Coins | KuCoin-Spot | 2.5 Spike | 8x | 1:3) Bot शुरू हो रहा है...")
    run_bot_once()
