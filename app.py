import os
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
import xml.etree.ElementTree as ET

from flask import Flask, jsonify, render_template, request
import pandas as pd
import numpy as np
import requests
import yfinance as yf
from scipy.signal import find_peaks
import nltk
from nltk.sentiment.vader import SentimentIntensityAnalyzer

# โหลด NLTK Lexicon สำหรับวิเคราะห์ Sentiment
nltk.download("vader_lexicon", quiet=True)

app = Flask(__name__)
sia = SentimentIntensityAnalyzer()

# --- IN-MEMORY CACHE (TTL) ---
_cache = {}

def get_cache(key):
    item = _cache.get(key)
    if not item:
        return None
    value, expire_at = item
    if time.time() < expire_at:
        return value
    del _cache[key]
    return None

def set_cache(key, value, ttl_seconds):
    _cache[key] = (value, time.time() + ttl_seconds)


# --- CIRCUIT BREAKER & TOGGLE FOR YAHOO CRUMB (401/429) ---
# ปิดเป็นค่าเริ่มต้นบน Render เพื่อไม่ให้เสียเวลารอ HTTP 401 Invalid Crumb
# ถ้าอยากเปิดใช้ (เช่น ตอนรันในเครื่องตัวเอง) ให้ตั้ง env: ENABLE_YAHOO_CRUMB=true
ENABLE_YAHOO_CRUMB_FEATURES = os.environ.get("ENABLE_YAHOO_CRUMB", "false").lower() == "true"

_yahoo_blocked_until = 0

def _is_yahoo_crumb_blocked():
    return time.time() < _yahoo_blocked_until

def _mark_yahoo_crumb_blocked(cooldown_seconds=1800):
    global _yahoo_blocked_until
    _yahoo_blocked_until = time.time() + cooldown_seconds


def calculate_rsi(series, period=14):
    delta = series.diff()
    gain = (delta.where(delta > 0, 0)).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=period).mean()
    rs = gain / loss
    return 100 - (100 / (1 + rs))


# --- 1. SCRAPE NEWS & SORT BY DATE (WITH 10-MIN CACHE) ---
def scrape_news_vader(ticker_symbol):
    clean_ticker = ticker_symbol.upper().strip()
    cache_key = f"news:{clean_ticker}"
    cached = get_cache(cache_key)
    if cached is not None:
        return cached

    ticker_map = {
        "MU": "Micron Technology",
        "PLTR": "Palantir Technologies",
        "NVDA": "NVIDIA",
        "AAPL": "Apple",
        "MSFT": "Microsoft",
        "AMZN": "Amazon",
        "GOOGL": "Alphabet Google",
        "META": "Meta Platforms",
        "TSLA": "Tesla",
        "AMD": "AMD",
        "GC=F": "Gold market inflation",
        "XAUUSD": "Gold market inflation",
        "SI=F": "Silver market",
        "BTC-USD": "Bitcoin crypto",
    }

    search_term = ticker_map.get(clean_ticker, f"{clean_ticker} stock")
    parsed_news = []

    try:
        rss_url = f"https://news.google.com/rss/search?q={search_term}&hl=en-US&gl=US&ceid=US:en"
        headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
        res = requests.get(rss_url, headers=headers, timeout=4)

        if res.status_code == 200:
            root = ET.fromstring(res.content)
            for item in root.findall(".//item"):
                title_elem = item.find("title")
                pubdate_elem = item.find("pubDate")
                if title_elem is None or pubdate_elem is None:
                    continue

                title = title_elem.text
                clean_title = title.rsplit(" - ", 1)[0] if " - " in title else title
                raw_date = pubdate_elem.text

                dt_obj = datetime.min
                try:
                    dt_obj = datetime.strptime(raw_date[5:25], "%d %b %Y %H:%M:%S")
                    formatted_time = dt_obj.strftime("%b-%d %I:%M%p")
                except Exception:
                    try:
                        dt_obj = datetime.strptime(raw_date[:25], "%a, %d %b %Y %H:%M:%S")
                        formatted_time = dt_obj.strftime("%b-%d %I:%M%p")
                    except Exception:
                        formatted_time = raw_date[:22]

                score = float(sia.polarity_scores(clean_title)["compound"])
                sentiment = (
                    "BULLISH" if score >= 0.05
                    else ("BEARISH" if score <= -0.05 else "NEUTRAL")
                )

                parsed_news.append({
                    "dt_obj": dt_obj,
                    "time": formatted_time,
                    "headline": clean_title,
                    "sentiment": sentiment,
                    "score": round(score, 2),
                })

            parsed_news = sorted(parsed_news, key=lambda x: x["dt_obj"], reverse=True)[:15]
            for n in parsed_news:
                del n["dt_obj"]

        set_cache(cache_key, parsed_news, ttl_seconds=600)  # Cache 10 นาที
    except Exception as e:
        print("News Scrape Error:", e)

    return parsed_news


# --- HELPER FUNCTIONS (WITH CACHE & CIRCUIT BREAKER) ---
def fetch_history(clean_symbol, period, interval):
    cache_key = f"hist:{clean_symbol}:{period}:{interval}"
    cached = get_cache(cache_key)
    if cached is not None:
        return cached

    df = yf.Ticker(clean_symbol).history(period=period, interval=interval)
    if not df.empty:
        set_cache(cache_key, df, ttl_seconds=120)  # Cache 2 นาที
    return df


def fetch_dividend_yield(clean_symbol):
    if not ENABLE_YAHOO_CRUMB_FEATURES or _is_yahoo_crumb_blocked():
        return 0.0

    cache_key = f"div:{clean_symbol}"
    cached = get_cache(cache_key)
    if cached is not None:
        return cached

    dividend_yield_pct = 0.0
    try:
        info = yf.Ticker(clean_symbol).info
        if not info:  # โดน 401 yfinance จะคืน {} เงียบๆ
            _mark_yahoo_crumb_blocked()
            return 0.0
        div_yield = info.get("dividendYield") or info.get("yield")
        if div_yield is not None:
            dividend_yield_pct = float(div_yield * 100 if div_yield < 1 else div_yield)
        set_cache(cache_key, dividend_yield_pct, ttl_seconds=21600)  # Cache 6 ชั่วโมง
    except Exception:
        _mark_yahoo_crumb_blocked()
        dividend_yield_pct = 0.0

    return dividend_yield_pct


def fetch_quarterly_financials(clean_symbol):
    if not ENABLE_YAHOO_CRUMB_FEATURES or _is_yahoo_crumb_blocked():
        return []

    cache_key = f"qfin:{clean_symbol}"
    cached = get_cache(cache_key)
    if cached is not None:
        return cached

    quarterly_financials = []
    try:
        q_df = yf.Ticker(clean_symbol).quarterly_financials
        if q_df is None or q_df.empty:  # โดน 401 yfinance จะคืน empty DataFrame
            _mark_yahoo_crumb_blocked()
            return []
        cols = q_df.columns[:4]
        for col in cols:
            date_str = col.strftime("%Y-Q%q") if hasattr(col, "strftime") else str(col)[:10]
            rev = float(q_df.loc["Total Revenue", col]) if "Total Revenue" in q_df.index else 0.0
            net_inc = float(q_df.loc["Net Income", col]) if "Net Income" in q_df.index else 0.0
            quarterly_financials.append({
                "quarter": date_str,
                "revenue": round(rev / 1e6, 2),
                "net_income": round(net_inc / 1e6, 2),
            })
        set_cache(cache_key, quarterly_financials, ttl_seconds=21600)  # Cache 6 ชั่วโมง
    except Exception:
        _mark_yahoo_crumb_blocked()

    return quarterly_financials


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/api/analyze")
def analyze():
    ticker_symbol = request.args.get("ticker", "PLTR").upper().strip()
    period = request.args.get("period", "6mo")
    interval = request.args.get("interval", "1d")

    ticker_map = {
        "XAUUSD": "GC=F",
        "XAU/USD": "GC=F",
        "GOLD": "GC=F",
        "SILVER": "SI=F",
        "BTCUSD": "BTC-USD",
        "ETHUSD": "ETH-USD",
    }
    clean_symbol = ticker_map.get(ticker_symbol, ticker_symbol)

    try:
        # --- ดึงข้อมูลพร้อมกัน (Parallel) ---
        with ThreadPoolExecutor(max_workers=4) as executor:
            f_hist = executor.submit(fetch_history, clean_symbol, period, interval)
            f_div = executor.submit(fetch_dividend_yield, clean_symbol)
            f_qfin = executor.submit(fetch_quarterly_financials, clean_symbol)
            f_news = executor.submit(scrape_news_vader, ticker_symbol)

            df = f_hist.result().copy()
            dividend_yield_pct = f_div.result()
            quarterly_financials = f_qfin.result()
            news_data = f_news.result()

        if df.empty:
            return jsonify({"error": f"ไม่พบข้อมูลสำหรับสัญลักษณ์ {ticker_symbol}"}), 404

        df["EMA_20"] = df["Close"].ewm(span=20, adjust=False).mean()
        df["EMA_50"] = df["Close"].ewm(span=50, adjust=False).mean()
        df["RSI"] = calculate_rsi(df["Close"])

        highs, lows = df["High"].values, df["Low"].values
        peaks_high, _ = find_peaks(highs, distance=10, prominence=2)
        peaks_low, _ = find_peaks(-lows, distance=10, prominence=2)

        last_h_idx = peaks_high[-1] if len(peaks_high) > 0 else np.argmax(highs)
        last_l_idx = peaks_low[-1] if len(peaks_low) > 0 else np.argmin(lows)
        swing_high, swing_low = highs[last_h_idx], lows[last_l_idx]
        diff = swing_high - swing_low

        is_uptrend = bool(last_h_idx > last_l_idx)

        gz_top = (swing_high - (0.500 * diff)) if is_uptrend else (swing_low + (0.618 * diff))
        gz_bottom = (swing_high - (0.618 * diff)) if is_uptrend else (swing_low + (0.500 * diff))

        current_price = float(df["Close"].iloc[-1])
        current_rsi = float(df["RSI"].iloc[-1])

        gz_min = float(min(gz_top, gz_bottom))
        gz_max = float(max(gz_top, gz_bottom))
        in_gz = bool(gz_min <= current_price <= gz_max)

        supply_top = float(swing_high)
        supply_bottom = float(max(df["Open"].iloc[last_h_idx], df["Close"].iloc[last_h_idx]))
        demand_bottom = float(swing_low)
        demand_top = float(min(df["Open"].iloc[last_l_idx], df["Close"].iloc[last_l_idx]))

        # --- SIGNAL DETECTION ENGINE ---
        signal_code = "HOLD"
        signal_text = "ยังไม่พบสัญญาณเทรดที่ชัดเจน ณ ตอนนี้ (เน้นถือหรือรอดูทรง)"
        signal_color = "#7A838D"

        if in_gz and current_rsi <= 48 and is_uptrend:
            signal_code = "STRONG_BUY"
            signal_text = "🟢 STRONG BUY: ราคาอยู่ใน Golden Zone + RSI พักตัว + โครงสร้างขาขึ้น"
            signal_color = "#00E676"
        elif in_gz and is_uptrend:
            signal_code = "BUY"
            signal_text = "🟢 BUY SIGNAL: ราคาหลุดเข้าสู่ Golden Zone ในเทรนด์ขาขึ้น"
            signal_color = "#2ED88A"
        elif current_rsi >= 70:
            signal_code = "OVERBOUGHT"
            signal_text = "🔴 OVERBOUGHT: RSI เข้าเขตซื้อมากเกินไป ระวังแรงขายกำไรระยะสั้น"
            signal_color = "#FF5252"
        elif not is_uptrend and current_price < demand_top:
            signal_code = "BEARISH_DANGER"
            signal_text = "⚠️ DANGER: หลุดแนวรับสำคัญและอยู่ในเทรนด์ขาลง แนะนำหลีกเลี่ยง"
            signal_color = "#FF1744"

        stop_loss = round(demand_bottom * 0.985, 2)
        take_profit = round(supply_top * 0.99, 2)

        risk = current_price - stop_loss
        reward = take_profit - current_price
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0.0

        avg_score = float(np.mean([n["score"] for n in news_data])) if news_data else 0.0
        overall_sentiment = (
            "OVERALL BULLISH" if avg_score >= 0.05
            else ("OVERALL BEARISH" if avg_score <= -0.05 else "NEUTRAL")
        )

        trend_str = "ขาขึ้น (Bullish)" if is_uptrend else "ขาลง (Bearish)"
        gz_str = "พักตัวเข้าสู่ Golden Zone" if in_gz else "อยู่นอกกรอบ Golden Zone"

        ai_summary = (
            f"{ticker_symbol} มีแนวโน้มภาพรวมเป็น{trend_str} ข่าวรอบ 30 วันมีมุมมอง {overall_sentiment} (Score: {avg_score:+.3f}) "
            f"ปัจจุบันราคาอยู่ที่ ${current_price:.2f} (RSI {current_rsi:.1f}) {gz_str} "
            f"แนะนำกรอบบริหารความเสี่ยง SL ที่ ${stop_loss:.2f} และเป้าทำกำไร TP ที่ ${take_profit:.2f} (RR 1:{rr_ratio})"
        )

        chart_data = []
        for idx, row in df.iterrows():
            chart_data.append({
                "time": idx.strftime("%Y-%m-%d"),
                "open": float(row["Open"]),
                "high": float(row["High"]),
                "low": float(row["Low"]),
                "close": float(row["Close"]),
                "ema20": float(row["EMA_20"]) if not pd.isna(row["EMA_20"]) else None,
                "ema50": float(row["EMA_50"]) if not pd.isna(row["EMA_50"]) else None,
                "rsi": float(row["RSI"]) if not pd.isna(row["RSI"]) else None,
            })

        return jsonify({
            "ticker": ticker_symbol,
            "current_price": current_price,
            "rsi": current_rsi,
            "div_yield": dividend_yield_pct,
            "in_gz": in_gz,
            "gz_min": gz_min,
            "gz_max": gz_max,
            "is_uptrend": is_uptrend,
            "supply_top": supply_top,
            "supply_bottom": supply_bottom,
            "demand_top": demand_top,
            "demand_bottom": demand_bottom,
            "signal_code": signal_code,
            "signal_text": signal_text,
            "signal_color": signal_color,
            "stop_loss": stop_loss,
            "take_profit": take_profit,
            "rr_ratio": rr_ratio,
            "ai_summary": ai_summary,
            "chart_data": chart_data,
            "news": news_data,
            "news_avg_score": round(avg_score, 3),
            "news_overall": overall_sentiment,
            "quarterly_financials": quarterly_financials,
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/api/screener")
def screener():
    market = request.args.get("market", "popular")

    lists = {
        "popular": [
            "NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AMD",
            "PLTR", "WDC", "MU", "NFLX", "DELTA.BK", "ADVANC.BK", "GULF.BK",
            "PTT.BK", "BDMS.BK", "KBANK.BK", "CPALL.BK", "AOT.BK"
        ],
        "us": ["NVDA", "AAPL", "MSFT", "AMZN", "GOOGL", "META", "TSLA", "AMD", "PLTR", "AVGO", "INTC", "ORCL"],
        "thai": ["DELTA.BK", "ADVANC.BK", "GULF.BK", "PTT.BK", "BDMS.BK", "KBANK.BK", "CPALL.BK", "AOT.BK", "BBL.BK", "SCB.BK"]
    }

    target_list = lists.get(market, lists["popular"])
    matched = []

    for symbol in target_list:
        try:
            df = yf.download(symbol, period="3mo", interval="1d", progress=False)
            if isinstance(df.columns, pd.MultiIndex):
                df.columns = df.columns.get_level_values(0)
            if df.empty or len(df) < 20:
                continue

            highs, lows, closes = df["High"].values, df["Low"].values, df["Close"].values
            p_high, _ = find_peaks(highs, distance=10, prominence=2)
            p_low, _ = find_peaks(-lows, distance=10, prominence=2)

            lh = p_high[-1] if len(p_high) > 0 else np.argmax(highs)
            ll = p_low[-1] if len(p_low) > 0 else np.argmin(lows)

            sh, sl, cp = highs[lh], lows[ll], closes[-1]
            diff = sh - sl
            uptrend = bool(lh > ll)

            gz_top = (sh - (0.500 * diff)) if uptrend else (sl + (0.618 * diff))
            gz_bottom = (sh - (0.618 * diff)) if uptrend else (sl + (0.500 * diff))

            gz_min, gz_max = min(gz_top, gz_bottom), max(gz_top, gz_bottom)

            if gz_min <= cp <= gz_max:
                rsi = float(calculate_rsi(df["Close"]).iloc[-1])
                matched.append({
                    "symbol": symbol,
                    "price": float(cp),
                    "gz_min": float(gz_min),
                    "gz_max": float(gz_max),
                    "rsi": round(rsi, 1),
                    "trend": "Uptrend" if uptrend else "Downtrend",
                })
        except Exception:
            continue

    return jsonify({"matched": matched})


if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
