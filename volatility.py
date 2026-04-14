"""
volatility.py — Sinclair-based volatility metrics and alert generation.

Key insight from "Volatility Trading": volatility is strongly mean-reverting.
We compute metrics but only surface them when they cross meaningful thresholds.
"""

import logging
import numpy as np
import pandas as pd
from scipy.stats import percentileofscore

logger = logging.getLogger(__name__)


# ── Core computations ──────────────────────────────────────────────────────────

def log_returns(close: pd.Series) -> pd.Series:
    return np.log(close / close.shift(1)).dropna()


def historical_volatility(returns: pd.Series, window: int) -> pd.Series:
    """
    Zero-mean close-to-close HV estimator, annualized.
    Sinclair recommends not subtracting the mean for short windows (10-30 days)
    because the mean return is noise at that scale.
    """
    return np.sqrt(252 * returns.pow(2).rolling(window).mean())


def vol_cone_percentile(returns: pd.Series, window: int) -> dict:
    """
    Computes the percentile rank of the most recent HV reading within its
    own historical distribution (using all available history).
    Returns: {current_hv, percentile, p25, p50, p75}
    """
    hv_series = historical_volatility(returns, window).dropna()
    if len(hv_series) < window + 10:
        return {}
    current_hv = hv_series.iloc[-1]
    pct = percentileofscore(hv_series.values, current_hv, kind="rank")
    return {
        "window": window,
        "current_hv": round(float(current_hv), 4),
        "percentile": round(pct, 1),
        "p25": round(float(np.percentile(hv_series, 25)), 4),
        "p50": round(float(np.percentile(hv_series, 50)), 4),
        "p75": round(float(np.percentile(hv_series, 75)), 4),
    }


def mean_reversion_zscore(returns: pd.Series, window: int = 20, lookback: int = 252) -> float | None:
    """
    Z-score of current HV vs its own recent mean/std.
    Sinclair: vol is more mean-reverting than price; z-scores beyond ±1.5 are actionable.
    """
    hv_series = historical_volatility(returns, window).dropna()
    if len(hv_series) < lookback:
        return None
    recent = hv_series.iloc[-lookback:]
    mean = recent.mean()
    std = recent.std()
    if std == 0:
        return None
    return round(float((hv_series.iloc[-1] - mean) / std), 2)


def garch_forecast(returns: pd.Series) -> float | None:
    """
    Fits GARCH(1,1) and returns one-step-ahead annualized vol forecast.
    Returns None on convergence failure.
    """
    try:
        from arch import arch_model
        # Scale returns by 100 for numerical stability (standard practice with arch)
        r = returns.dropna() * 100
        if len(r) < 100:
            return None
        model = arch_model(r, vol="Garch", p=1, q=1, dist="Normal")
        res = model.fit(disp="off", show_warning=False)
        # One-step variance forecast, scaled back and annualized
        forecast_var = res.forecast(horizon=1).variance.values[-1, 0]
        annualized_vol = round(float(np.sqrt(forecast_var / 100**2 * 252)), 4)
        return annualized_vol
    except Exception as e:
        logger.debug(f"GARCH fitting failed: {e}")
        return None


def volume_weighted_vol(returns: pd.Series, volume: pd.Series, window: int = 20) -> float | None:
    """
    Weights each squared return by its relative volume over the window.
    High-volume moves are treated as more 'real' than low-volume moves.
    """
    try:
        r = returns.dropna()
        v = volume.reindex(r.index).dropna()
        aligned = pd.DataFrame({"r": r, "v": v}).dropna().iloc[-window:]
        if len(aligned) < window // 2:
            return None
        rel_vol = aligned["v"] / aligned["v"].sum()
        vwv = float(np.sqrt(252 * (rel_vol * aligned["r"].pow(2)).sum()))
        return round(vwv, 4)
    except Exception as e:
        logger.debug(f"Volume-weighted vol failed: {e}")
        return None


# ── Alert generation ───────────────────────────────────────────────────────────

def check_alerts(
    symbol: str,
    quote: dict,
    df: pd.DataFrame,
    iv: float | None,
    config: dict,
) -> list[dict]:
    """
    Runs all alert checks for one ticker. Returns a (possibly empty) list of alert dicts.
    Each alert: {symbol, type, message, severity}  severity: "high" | "medium"
    """
    alerts = []
    if df.empty or len(df) < 30:
        return alerts

    close = df["Close"]
    volume = df["Volume"]
    returns = log_returns(close)

    # 1. Big price move
    if quote:
        change = abs(quote.get("change_pct", 0))
        threshold = config.get("big_move_threshold_pct", 3.0)
        if change >= threshold:
            direction = "up" if quote["change_pct"] > 0 else "down"
            alerts.append({
                "symbol": symbol,
                "type": "price_move",
                "message": f"Price moved {direction} {change:.1f}% (threshold: {threshold}%)",
                "severity": "high" if change >= threshold * 1.5 else "medium",
            })

    # 2. Unusual volume
    if quote:
        vol_ratio = quote.get("volume_ratio", 1.0)
        multiplier = config.get("high_volume_multiplier", 2.0)
        if vol_ratio >= multiplier:
            alerts.append({
                "symbol": symbol,
                "type": "unusual_volume",
                "message": f"Volume {vol_ratio:.1f}× its 20-day average",
                "severity": "high" if vol_ratio >= multiplier * 1.5 else "medium",
            })

    # 3. Vol z-score
    zscore = mean_reversion_zscore(returns, window=config.get("hv_window", 20))
    if zscore is not None:
        threshold = config.get("vol_alert_zscore", 1.5)
        if abs(zscore) >= threshold:
            direction = "elevated" if zscore > 0 else "suppressed"
            alerts.append({
                "symbol": symbol,
                "type": "vol_zscore",
                "message": f"20-day HV is {direction} (z-score: {zscore:+.2f})",
                "severity": "high" if abs(zscore) >= threshold * 1.5 else "medium",
            })

    # 4. IV/HV ratio
    if iv is not None:
        hv_series = historical_volatility(returns, 20).dropna()
        if len(hv_series) > 0:
            hv20 = float(hv_series.iloc[-1])
            if hv20 > 0:
                ratio = iv / hv20
                lo, hi = config.get("iv_hv_ratio_alert", [0.8, 1.2])
                if ratio > hi:
                    alerts.append({
                        "symbol": symbol,
                        "type": "iv_hv",
                        "message": f"Options look expensive: IV/HV = {ratio:.2f} (IV {iv*100:.1f}% vs HV {hv20*100:.1f}%)",
                        "severity": "medium",
                    })
                elif ratio < lo:
                    alerts.append({
                        "symbol": symbol,
                        "type": "iv_hv",
                        "message": f"Options look cheap: IV/HV = {ratio:.2f} (IV {iv*100:.1f}% vs HV {hv20*100:.1f}%)",
                        "severity": "medium",
                    })

    return alerts


def analyze_ticker(symbol: str, df: pd.DataFrame, iv: float | None, config: dict) -> dict:
    """
    Computes core vol metrics for one ticker. Returns a summary dict.
    """
    if df.empty or len(df) < 30:
        return {"symbol": symbol, "error": "insufficient data"}

    close = df["Close"]
    volume = df["Volume"]
    returns = log_returns(close)
    window = config.get("hv_window", 20)

    hv_series = historical_volatility(returns, window).dropna()
    hv20 = float(hv_series.iloc[-1]) if len(hv_series) > 0 else None
    zscore = mean_reversion_zscore(returns, window)
    garch = garch_forecast(returns)
    vwv = volume_weighted_vol(returns, volume, window)
    cone = vol_cone_percentile(returns, window)

    return {
        "symbol": symbol,
        "hv20": round(hv20 * 100, 2) if hv20 else None,      # as %
        "iv": round(iv * 100, 2) if iv else None,              # as %
        "iv_hv_ratio": round(iv / hv20, 2) if (iv and hv20) else None,
        "garch_forecast": round(garch * 100, 2) if garch else None,  # as %
        "vol_zscore": zscore,
        "vol_percentile": cone.get("percentile"),
        "vwv": round(vwv * 100, 2) if vwv else None,          # as %
    }
