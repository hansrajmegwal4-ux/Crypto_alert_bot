from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
import os
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import requests


# --- Telegram कॉन्फ़िगरेशन ---
TELEGRAM_BOT_TOKEN = os.getenv("TELEGRAM_BOT_TOKEN", "").strip()
TELEGRAM_CHAT_ID = os.getenv("TELEGRAM_CHAT_ID", "").strip()
BOT_SCRIPT_NAME = Path(__file__).name

STATE_FILE = Path("paper_trades_1h_sweep.json")
CHART_FILE = Path("paper_trade_chart.png")


# --- 20 कॉइन्स की सूची ---
COINS_20: List[str] = [
    "BTC/USDT",
    "ETH/USDT",
    "SOL/USDT",
    "BNB/USDT",
    "XRP/USDT",
    "ADA/USDT",
    "AVAX/USDT",
    "DOGE/USDT",
    "LINK/USDT",
    "DOT/USDT",
    "TRX/USDT",
    "INJ/USDT",
    "UNI/USDT",
    "ATOM/USDT",
    "ARB/USDT",
    "NEAR/USDT",
    "SUI/USDT",
    "LTC/USDT",
    "PAXG/USDT",
    "BIGTIME/USDT",
]


@dataclass
class PaperTrade:
    trade_id: str
    symbol: str
    timeframe: str
    direction: str  # "LONG" या "SHORT"
    entry_price: float
    stop_loss: float
    target_1: float
    target_2: float
    confluence_score: int
    opened_at: str
    status: str = "OPEN"  # "OPEN", "T1_HIT", "SEALED_T2", "SEALED_SL"
    closed_at: Optional[str] = None
    t1_notified: bool = False
    t2_notified: bool = False
    sl_notified: bool = False


def _with_source_header(text: str) -> str:
    header = f"📄 Source: {BOT_SCRIPT_NAME}"
    if text.startswith(header):
        return text
    return f"{header}\n{text}"


def send_telegram_message(text: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram Bot Token या Chat ID मौजूद नहीं है।")
        return False
    payload_text = _with_source_header(text)
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendMessage"
    try:
        resp = requests.post(
            url,
            json={"chat_id": TELEGRAM_CHAT_ID, "text": payload_text},
            timeout=20,
        )
        resp.raise_for_status()
        ok = bool(resp.json().get("ok"))
        print(f"[TG] sendMessage ok={ok}")
        return ok
    except Exception as exc:
        print(f"[ERROR] Telegram मैसेज भेजने में त्रुटि: {exc}")
        return False


def send_telegram_photo(photo_path: Path, caption: str) -> bool:
    if not TELEGRAM_BOT_TOKEN or not TELEGRAM_CHAT_ID:
        print("[WARN] Telegram Bot Token या Chat ID मौजूद नहीं है।")
        return False
    payload_caption = _with_source_header(caption)[:1020]
    url = f"https://api.telegram.org/bot{TELEGRAM_BOT_TOKEN}/sendPhoto"
    try:
        with open(photo_path, "rb") as img_file:
            resp = requests.post(
                url,
                data={"chat_id": TELEGRAM_CHAT_ID, "caption": payload_caption},
                files={"photo": img_file},
                timeout=30,
            )
        resp.raise_for_status()
        ok = bool(resp.json().get("ok"))
        print(f"[TG] sendPhoto ok={ok}")
        return ok
    except Exception as exc:
        print(f"[ERROR] Telegram चार्ट भेजने में त्रुटि: {exc}")
        return send_telegram_message(caption)


def symbol_to_coindcx_pair(symbol: str) -> str:
    """
    'BTC/USDT' -> 'B-BTC_USDT'
    """
    clean = symbol.strip().upper().replace("/", "_")
    return f"B-{clean}"


def fetch_coindcx_1h_ohlcv(
    symbol: str,
    timeframe: str = "1h",
    limit: int = 120,
) -> pd.DataFrame:
    """
    CoinDCX पब्लिक कैंडल API से बंद (closed) 1H OHLCV कैंडल लेकर DataFrame लौटाता है।
    """
    pair = symbol_to_coindcx_pair(symbol)
    url = "https://public.coindcx.com/market_data/candles"
    params = {
        "pair": pair,
        "interval": timeframe,
        "limit": limit,
    }
    resp = requests.get(url, params=params, timeout=20)
    resp.raise_for_status()
    rows = resp.json()

    if not isinstance(rows, list) or len(rows) < 30:
        return pd.DataFrame()

    df = pd.DataFrame(rows)
    required_cols = {"open", "high", "low", "close", "volume"}
    if not required_cols.issubset(df.columns):
        return pd.DataFrame()

    if "time" in df.columns:
        df["time_num"] = pd.to_numeric(df["time"], errors="coerce")
        df = df.sort_values("time_num").reset_index(drop=True)

    # अस्थिर चालू कैंडल को बाहर केवल बंद कैंडल का डेटा रखें
    closed_df = df.iloc[:-1].copy()
    for col in ["open", "high", "low", "close", "volume"]:
        closed_df[col] = pd.to_numeric(closed_df[col], errors="coerce")

    closed_df = closed_df.dropna(subset=["open", "high", "low", "close"])
    return closed_df.tail(limit).reset_index(drop=True)


def generate_trade_chart(
    df: pd.DataFrame,
    trade: PaperTrade,
    stage_label: str,
    out_path: Path = CHART_FILE,
    stamp_type: Optional[str] = None,  # "T1", "PASS", "FAIL", या None
) -> Path:
    """
    आखिरी 50 1H कैंडल पर Entry, Target 1, Target 2 और Stop Loss की लाइनें
    तथा मौजूदा स्टेज का चार्ट (और सील बैज) बनाता है।
    """
    sub = df.tail(50).reset_index(drop=True)
    x = np.arange(len(sub))

    fig, ax = plt.subplots(figsize=(9.5, 5.2), dpi=130)
    fig.patch.set_facecolor("#0f131a")
    ax.set_facecolor("#0f131a")

    for i, row in sub.iterrows():
        o, h, l, c = float(row["open"]), float(row["high"]), float(row["low"]), float(row["close"])
        color = "#26a69a" if c >= o else "#ef5350"
        ax.vlines(i, l, h, color=color, linewidth=1.1)
        body_low = min(o, c)
        body_h = max(abs(c - o), (h - l) * 0.05, 1e-9)
        ax.add_patch(
            plt.Rectangle(
                (i - 0.32, body_low),
                0.64,
                body_h,
                facecolor=color,
                edgecolor=color,
            )
        )

    if "ema_9" in sub.columns:
        ax.plot(x, sub["ema_9"], color="#94a3b8", linewidth=1.2, label="EMA 9")
    if "ema_20" in sub.columns:
        ax.plot(x, sub["ema_20"], color="#ffa726", linewidth=1.2, label="EMA 20")

    ax.axhline(
        trade.entry_price,
        color="#ffffff",
        linestyle="-.",
        linewidth=1.3,
        label=f"Entry: {trade.entry_price:.6f}",
    )
    ax.axhline(
        trade.target_1,
        color="#66bb6a",
        linestyle="--",
        linewidth=1.35,
        label=f"Target 1: {trade.target_1:.6f}",
    )
    ax.axhline(
        trade.target_2,
        color="#4dd0e1",
        linestyle="-.",
        linewidth=1.35,
        label=f"Target 2 (Seal): {trade.target_2:.6f}",
    )
    ax.axhline(
        trade.stop_loss,
        color="#ff5252",
        linestyle=":",
        linewidth=1.4,
        label=f"Stop Loss: {trade.stop_loss:.6f}",
    )

    ax.set_title(
        f"{stage_label} | {trade.symbol} ({trade.timeframe}) - {trade.direction}",
        color="#e2e8f0",
        fontsize=10.5,
        pad=10,
    )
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


def add_1h_indicators(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    for col in ["open", "high", "low", "close", "volume"]:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    out["ema_9"] = out["close"].ewm(span=9, adjust=False).mean()
    out["ema_20"] = out["close"].ewm(span=20, adjust=False).mean()

    bb_mid = out["close"].rolling(20).mean()
    bb_std = out["close"].rolling(20).std()
    out["bb_upper"] = bb_mid + 2.0 * bb_std
    out["bb_lower"] = bb_mid - 2.0 * bb_std

    delta = out["close"].diff()
    gain = delta.clip(lower=0).rolling(14).mean()
    loss = (-delta.clip(upper=0)).rolling(14).mean()
    rs = gain / loss.replace(0, np.nan)
    out["rsi"] = 100.0 - (100.0 / (1.0 + rs))

    ema12 = out["close"].ewm(span=12, adjust=False).mean()
    ema26 = out["close"].ewm(span=26, adjust=False).mean()
    out["macd"] = ema12 - ema26
    out["macd_signal"] = out["macd"].ewm(span=9, adjust=False).mean()
    out["macd_hist"] = out["macd"] - out["macd_signal"]

    out["vol_sma_20"] = out["volume"].rolling(20).mean()
    return out


def score_5_point_confluence(df: pd.DataFrame, direction: str) -> Tuple[int, List[str]]:
    curr = df.iloc[-1]
    prev = df.iloc[-2]
    score = 0
    passed: List[str] = []

    if direction == "LONG":
        if curr["ema_9"] > prev["ema_9"] and curr["close"] > curr["ema_9"]:
            score += 1
            passed.append("EMA_9_20")
        if prev["low"] <= prev["bb_lower"] or curr["low"] <= curr["bb_lower"]:
            score += 1
            passed.append("BB_RECLAIM")
        if pd.notna(curr["rsi"]) and pd.notna(prev["rsi"]) and curr["rsi"] > prev["rsi"]:
            score += 1
            passed.append("RSI_TURN")
        if pd.notna(curr["macd_hist"]) and pd.notna(prev["macd_hist"]) and curr["macd_hist"] > prev["macd_hist"]:
            score += 1
            passed.append("MACD_UP")
        if pd.notna(curr["vol_sma_20"]) and curr["vol_sma_20"] > 0 and curr["volume"] >= curr["vol_sma_20"]:
            score += 1
            passed.append("VOLUME")
    else:
        if curr["ema_9"] < prev["ema_9"] and curr["close"] < curr["ema_9"]:
            score += 1
            passed.append("EMA_9_20")
        if prev["high"] >= prev["bb_upper"] or curr["high"] >= curr["bb_upper"]:
            score += 1
            passed.append("BB_REJECT")
        if pd.notna(curr["rsi"]) and pd.notna(prev["rsi"]) and curr["rsi"] < prev["rsi"]:
            score += 1
            passed.append("RSI_TURN")
        if pd.notna(curr["macd_hist"]) and pd.notna(prev["macd_hist"]) and curr["macd_hist"] < prev["macd_hist"]:
            score += 1
            passed.append("MACD_DOWN")
        if pd.notna(curr["vol_sma_20"]) and curr["vol_sma_20"] > 0 and curr["volume"] >= curr["vol_sma_20"]:
            score += 1
            passed.append("VOLUME")

    return score, passed


def check_new_entry_signal(
    df: pd.DataFrame,
    symbol: str,
    timeframe: str = "1h",
    range_lookback: int = 12,
    min_confluence: int = 3,
    sl_buffer_pct: float = 0.002,
    rr_target_2: float = 3.0,
) -> Optional[PaperTrade]:
    if df is None or len(df) < range_lookback + 25:
        return None

    data = add_1h_indicators(df)
    last = data.iloc[-1]

    range_window = data.iloc[-(range_lookback + 1) : -1]
    range_low = float(range_window["low"].min())
    range_high = float(range_window["high"].max())
    range_mid = (range_low + range_high) / 2.0

    if range_high <= range_low or pd.isna(last["close"]):
        return None

    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    # LONG Sweep + Reclaim
    if float(last["low"]) <= range_low and float(last["close"]) > range_low:
        score, _ = score_5_point_confluence(data, "LONG")
        if score >= min_confluence:
            entry = float(last["close"])
            sl = float(last["low"]) * (1.0 - sl_buffer_pct)
            risk = max(entry - sl, 1e-12)
            t1 = range_mid if range_mid > entry * 1.002 else entry + risk * 1.5
            t2 = max(range_high, entry + rr_target_2 * risk)
            return PaperTrade(
                trade_id=f"{symbol}_{timeframe}_{now_str}",
                symbol=symbol,
                timeframe=timeframe,
                direction="LONG",
                entry_price=entry,
                stop_loss=sl,
                target_1=float(t1),
                target_2=float(t2),
                confluence_score=score,
                opened_at=now_str,
            )

    # SHORT Sweep + Reclaim
    if float(last["high"]) >= range_high and float(last["close"]) < range_high:
        score, _ = score_5_point_confluence(data, "SHORT")
        if score >= min_confluence:
            entry = float(last["close"])
            sl = float(last["high"]) * (1.0 + sl_buffer_pct)
            risk = max(sl - entry, 1e-12)
            t1 = range_mid if range_mid < entry * 0.998 else entry - risk * 1.5
            t2 = min(range_low, entry - rr_target_2 * risk)
            return PaperTrade(
                trade_id=f"{symbol}_{timeframe}_{now_str}",
                symbol=symbol,
                timeframe=timeframe,
                direction="SHORT",
                entry_price=entry,
                stop_loss=sl,
                target_1=float(t1),
                target_2=float(t2),
                confluence_score=score,
                opened_at=now_str,
            )

    return None


def load_trades() -> List[PaperTrade]:
    if not STATE_FILE.exists():
        return []
    try:
        raw = json.loads(STATE_FILE.read_text(encoding="utf-8"))
        return [PaperTrade(**item) for item in raw]
    except Exception:
        return []


def save_trades(trades: List[PaperTrade]) -> None:
    STATE_FILE.write_text(
        json.dumps([asdict(t) for t in trades], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )


def process_paper_trades(
    trades: List[PaperTrade],
    dfs_by_symbol: Dict[str, pd.DataFrame],
) -> List[PaperTrade]:
    now_str = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M UTC")

    for trade in trades:
        if trade.status in ("SEALED_T2", "SEALED_SL"):
            continue

        df = dfs_by_symbol.get(trade.symbol)
        if df is None or df.empty:
            continue

        data = add_1h_indicators(df)
        last = data.iloc[-1]
        high_val = float(last["high"])
        low_val = float(last["low"])
        close_val = float(last["close"])

        if trade.direction == "LONG":
            if not trade.t1_notified and not trade.sl_notified and low_val <= trade.stop_loss:
                trade.status = "SEALED_SL"
                trade.sl_notified = True
                trade.closed_at = now_str
                chart_path = generate_trade_chart(
                    data, trade, "SL HIT - FAILED", stamp_type="FAIL"
                )
                caption = (
                    "🛑 STOP LOSS HIT (SEALED - FAILED)\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | LONG [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"SL: {trade.stop_loss:.6f} | Close: {close_val:.6f}"
                )
                send_telegram_photo(chart_path, caption)
                continue

            if not trade.t1_notified and high_val >= trade.target_1:
                trade.t1_notified = True
                trade.status = "T1_HIT"
                chart_path = generate_trade_chart(
                    data, trade, "TARGET 1 COMPLETED", stamp_type="T1"
                )
                caption = (
                    "✅ TARGET 1 COMPLETED\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | LONG [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"Target 1 (T1): {trade.target_1:.6f} (High: {high_val:.6f})\n"
                    f"Target 2 (T2): {trade.target_2:.6f}"
                )
                send_telegram_photo(chart_path, caption)

            if not trade.t2_notified and high_val >= trade.target_2:
                trade.t1_notified = True
                trade.t2_notified = True
                trade.status = "SEALED_T2"
                trade.closed_at = now_str
                chart_path = generate_trade_chart(
                    data, trade, "TARGET 2 COMPLETED - PASSED", stamp_type="PASS"
                )
                caption = (
                    "🏆 TARGET 2 COMPLETED (SEALED CONFIRMATION - PASSED)\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | LONG [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"Target 1 (T1): {trade.target_1:.6f}\n"
                    f"Target 2 (T2): {trade.target_2:.6f} (High: {high_val:.6f})"
                )
                send_telegram_photo(chart_path, caption)

        else:  # SHORT
            if not trade.t1_notified and not trade.sl_notified and high_val >= trade.stop_loss:
                trade.status = "SEALED_SL"
                trade.sl_notified = True
                trade.closed_at = now_str
                chart_path = generate_trade_chart(
                    data, trade, "SL HIT - FAILED", stamp_type="FAIL"
                )
                caption = (
                    "🛑 STOP LOSS HIT (SEALED - FAILED)\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | SHORT [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"SL: {trade.stop_loss:.6f} | Close: {close_val:.6f}"
                )
                send_telegram_photo(chart_path, caption)
                continue

            if not trade.t1_notified and low_val <= trade.target_1:
                trade.t1_notified = True
                trade.status = "T1_HIT"
                chart_path = generate_trade_chart(
                    data, trade, "TARGET 1 COMPLETED", stamp_type="T1"
                )
                caption = (
                    "✅ TARGET 1 COMPLETED\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | SHORT [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"Target 1 (T1): {trade.target_1:.6f} (Low: {low_val:.6f})\n"
                    f"Target 2 (T2): {trade.target_2:.6f}"
                )
                send_telegram_photo(chart_path, caption)

            if not trade.t2_notified and low_val <= trade.target_2:
                trade.t1_notified = True
                trade.t2_notified = True
                trade.status = "SEALED_T2"
                trade.closed_at = now_str
                chart_path = generate_trade_chart(
                    data, trade, "TARGET 2 COMPLETED - PASSED", stamp_type="PASS"
                )
                caption = (
                    "🏆 TARGET 2 COMPLETED (SEALED CONFIRMATION - PASSED)\n"
                    f"Coin: {trade.symbol} ({trade.timeframe}) | SHORT [{trade.confluence_score}/5]\n"
                    f"Entry: {trade.entry_price:.6f}\n"
                    f"Target 1 (T1): {trade.target_1:.6f}\n"
                    f"Target 2 (T2): {trade.target_2:.6f} (Low: {low_val:.6f})"
                )
                send_telegram_photo(chart_path, caption)

    return trades


def run_bot_once(
    symbols: List[str],
    fetch_ohlcv_fn: Callable[[str, str], pd.DataFrame],
    timeframe: str = "1h",
    min_confluence: int = 3,
) -> None:
    trades = load_trades()
    dfs_by_symbol: Dict[str, pd.DataFrame] = {}

    for sym in symbols:
        try:
            df = fetch_ohlcv_fn(sym, timeframe)
            if df is not None and not df.empty:
                dfs_by_symbol[sym] = df
        except Exception as exc:
            print(f"[WARN] {sym} डेटा लाने में त्रुटि: {exc}")

    print(f"[INFO] Sweep Reclaim डेटा मिला: {len(dfs_by_symbol)}/{len(symbols)} कॉइन्स")

    trades = process_paper_trades(trades, dfs_by_symbol)
    active_symbols = {t.symbol for t in trades if t.status in ("OPEN", "T1_HIT")}

    new_signals = 0
    for sym in symbols:
        if sym in active_symbols or sym not in dfs_by_symbol:
            continue

        new_trade = check_new_entry_signal(
            df=dfs_by_symbol[sym],
            symbol=sym,
            timeframe=timeframe,
            min_confluence=min_confluence,
        )
        if new_trade is not None:
            new_signals += 1
            trades.append(new_trade)
            enriched_df = add_1h_indicators(dfs_by_symbol[sym])
            chart_path = generate_trade_chart(
                enriched_df, new_trade, "NEW 1H PAPER TRADE ENTRY", stamp_type=None
            )
            caption = (
                "🚀 NEW 1H PAPER TRADE ENTRY\n"
                f"Coin: {new_trade.symbol} ({new_trade.timeframe})\n"
                f"Side: {new_trade.direction} | Confluence: {new_trade.confluence_score}/5\n"
                f"Entry: {new_trade.entry_price:.6f}\n"
                f"Target 1 (T1): {new_trade.target_1:.6f}\n"
                f"Target 2 (T2): {new_trade.target_2:.6f}\n"
                f"Stop Loss (SL): {new_trade.stop_loss:.6f}"
            )
            send_telegram_photo(chart_path, caption)

    save_trades(trades)
    print(f"रन पूरा हुआ। नए सिग्नल: {new_signals} | कुल रिकॉर्डेड ट्रेड्स: {len(trades)}")


if __name__ == "__main__":
    def coindcx_fetch_1h(symbol: str, tf: str) -> pd.DataFrame:
        return fetch_coindcx_1h_ohlcv(symbol=symbol, timeframe=tf, limit=120)

    run_bot_once(COINS_20, coindcx_fetch_1h, timeframe="1h", min_confluence=3)
