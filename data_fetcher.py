"""
data_fetcher.py — Fetches price history, volume, indices, and options IV via yfinance.
"""

import time
import logging
import yfinance as yf
import pandas as pd
import numpy as np

logger = logging.getLogger(__name__)

# Cache fetched tickers within a single run to avoid redundant API calls
_cache: dict = {}


def _get_ticker(symbol: str) -> yf.Ticker:
    return yf.Ticker(symbol)


def fetch_price_history(symbol: str, days: int = 504) -> pd.DataFrame:
    """
    Returns a DataFrame with columns [Open, High, Low, Close, Volume] indexed by date.
    Uses ~2 years of daily history by default (504 trading days ≈ 2 calendar years).
    """
    if symbol in _cache:
        return _cache[symbol]

    try:
        ticker = _get_ticker(symbol)
        # period="2y" gives enough history for 90-day HV + percentile ranking
        df = ticker.history(period="2y", auto_adjust=True)
        if df.empty:
            logger.warning(f"No price data returned for {symbol}")
            return pd.DataFrame()
        df.index = pd.to_datetime(df.index).tz_localize(None)
        _cache[symbol] = df
        time.sleep(0.3)  # polite rate limiting
        return df
    except Exception as e:
        logger.error(f"Failed to fetch price history for {symbol}: {e}")
        return pd.DataFrame()


def fetch_quote(symbol: str) -> dict:
    """
    Returns current price, daily change %, and volume for a symbol.
    Falls back to last two rows of history if fast_info is unavailable.
    """
    try:
        df = fetch_price_history(symbol)
        if df.empty or len(df) < 2:
            return {}

        prev_close = df["Close"].iloc[-2]
        last_close = df["Close"].iloc[-1]
        last_volume = df["Volume"].iloc[-1]
        change_pct = (last_close - prev_close) / prev_close * 100

        avg_volume_20 = df["Volume"].iloc[-21:-1].mean()
        volume_ratio = last_volume / avg_volume_20 if avg_volume_20 > 0 else 1.0

        return {
            "symbol": symbol,
            "price": round(last_close, 2),
            "prev_close": round(prev_close, 2),
            "change_pct": round(change_pct, 2),
            "volume": int(last_volume),
            "avg_volume_20": int(avg_volume_20),
            "volume_ratio": round(volume_ratio, 2),
            "date": df.index[-1].strftime("%Y-%m-%d"),
        }
    except Exception as e:
        logger.error(f"Failed to fetch quote for {symbol}: {e}")
        return {}


def fetch_options_iv(symbol: str) -> float | None:
    """
    Returns the at-the-money implied volatility from the nearest options expiry.
    Uses the average IV of the nearest-strike call and put to current price.
    Returns None if options data is unavailable.
    """
    try:
        ticker = _get_ticker(symbol)
        expirations = ticker.options
        if not expirations:
            return None

        chain = ticker.option_chain(expirations[0])
        quote = fetch_quote(symbol)
        if not quote:
            return None

        current_price = quote["price"]

        # Find nearest strike ATM
        calls = chain.calls[["strike", "impliedVolatility"]].dropna()
        puts = chain.puts[["strike", "impliedVolatility"]].dropna()

        if calls.empty or puts.empty:
            return None

        nearest_strike = calls.iloc[(calls["strike"] - current_price).abs().argsort()[:1]]["strike"].values[0]
        call_iv = calls[calls["strike"] == nearest_strike]["impliedVolatility"].values
        put_iv = puts[puts["strike"] == nearest_strike]["impliedVolatility"].values

        ivs = []
        if len(call_iv) > 0 and call_iv[0] > 0:
            ivs.append(call_iv[0])
        if len(put_iv) > 0 and put_iv[0] > 0:
            ivs.append(put_iv[0])

        if not ivs:
            return None
        return round(float(np.mean(ivs)), 4)

    except Exception as e:
        logger.debug(f"Options IV unavailable for {symbol}: {e}")
        return None


def fetch_index_data(indices: list[str], index_names: dict) -> list[dict]:
    """
    Returns a list of dicts with level, change%, and name for each index symbol.
    """
    results = []
    for symbol in indices:
        try:
            df = fetch_price_history(symbol)
            if df.empty or len(df) < 2:
                continue
            prev = df["Close"].iloc[-2]
            last = df["Close"].iloc[-1]
            change_pct = (last - prev) / prev * 100
            results.append({
                "symbol": symbol,
                "name": index_names.get(symbol, symbol),
                "level": round(last, 2),
                "change_pct": round(change_pct, 2),
                "date": df.index[-1].strftime("%Y-%m-%d"),
            })
        except Exception as e:
            logger.error(f"Failed to fetch index data for {symbol}: {e}")
    return results


def fetch_all_tickers(categories: dict) -> set[str]:
    """Returns deduplicated set of all tickers across all categories."""
    all_tickers = set()
    for tickers in categories.values():
        all_tickers.update(tickers)
    return all_tickers
