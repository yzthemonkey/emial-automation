"""
email_builder.py — Renders the Jinja2 HTML digest template with all data.
"""

import os
import logging
from datetime import datetime, timezone
from jinja2 import Environment, FileSystemLoader

logger = logging.getLogger(__name__)

# Category display config: icon and accent color
CATEGORY_STYLE = {
    "Mega 7":           {"icon": "🏔️",  "color": "#6366f1"},
    "Chinese Tech":     {"icon": "🇨🇳",  "color": "#ef4444"},
    "Quantum Computing":{"icon": "⚛️",  "color": "#8b5cf6"},
    "AI Infrastructure":{"icon": "🤖",  "color": "#0ea5e9"},
}
DEFAULT_STYLE = {"icon": "📊", "color": "#64748b"}


def _market_sentiment(indices: list[dict]) -> tuple[str, str]:
    """Derives a one-line sentiment summary from index moves."""
    if not indices:
        return "neutral", "Market data unavailable."

    changes = [i["change_pct"] for i in indices if i.get("change_pct") is not None]
    avg = sum(changes) / len(changes) if changes else 0

    vix = next((i for i in indices if i["symbol"] == "^VIX"), None)
    vix_change = vix["change_pct"] if vix else 0

    if avg >= 1.0 and vix_change <= 0:
        sentiment = "bullish"
        text = f"Markets broadly higher (avg {avg:+.2f}%), volatility subdued. Risk-on tone."
    elif avg <= -1.0 and vix_change >= 0:
        sentiment = "bearish"
        text = f"Markets under pressure (avg {avg:+.2f}%), VIX rising. Risk-off tone."
    elif avg >= 0.5:
        sentiment = "bullish"
        text = f"Markets modestly positive (avg {avg:+.2f}%). Mixed signals — monitor closely."
    elif avg <= -0.5:
        sentiment = "bearish"
        text = f"Markets softening (avg {avg:+.2f}%). Watch for follow-through selling."
    else:
        sentiment = "neutral"
        text = f"Markets relatively flat (avg {avg:+.2f}%). Low-conviction session."

    return sentiment, text


def build_email(
    categories_config: dict,
    quotes: dict,
    vol_data: dict,
    alerts: dict,
    news: dict,
    indices: list[dict],
    config: dict,
) -> str:
    """
    Assembles all data and renders the HTML email.

    categories_config: the "categories" dict from config.json
    quotes:    {symbol: quote_dict}
    vol_data:  {symbol: vol_analysis_dict}
    alerts:    {symbol: [alert_dict, ...]}
    news:      {"macro": [...], "categories": {...}, "tickers": {...}}
    indices:   list of index data dicts
    config:    full config dict
    """
    template_dir = os.path.join(os.path.dirname(__file__), "templates")
    env = Environment(loader=FileSystemLoader(template_dir), autoescape=True)
    template = env.get_template("digest.html")

    now = datetime.now(timezone.utc)
    run_date = now.strftime("%A, %B %d, %Y")
    run_time = now.strftime("%H:%M")

    # Build per-category data structures for the template
    template_categories = []
    quiet_tickers = []

    for cat_name, tickers in categories_config.items():
        style = CATEGORY_STYLE.get(cat_name, DEFAULT_STYLE)
        rows = []
        cat_has_activity = False

        for symbol in tickers:
            q = quotes.get(symbol, {})
            v = vol_data.get(symbol, {})
            symbol_alerts = alerts.get(symbol, [])
            ticker_news = news.get("tickers", {}).get(symbol, [])

            is_notable = bool(symbol_alerts) or bool(ticker_news)
            if is_notable:
                cat_has_activity = True

            rows.append({
                "symbol": symbol,
                "price": q.get("price"),
                "change_pct": q.get("change_pct"),
                "volume_ratio": q.get("volume_ratio"),
                "hv20": v.get("hv20"),
                "iv": v.get("iv"),
                "iv_hv_ratio": v.get("iv_hv_ratio"),
                "garch_forecast": v.get("garch_forecast"),
                "vol_zscore": v.get("vol_zscore"),
                "alerts": symbol_alerts,
                "ticker_news": ticker_news,
            })

        cat_news = news.get("categories", {}).get(cat_name, [])

        template_categories.append({
            "name": cat_name,
            "tickers": tickers,
            "icon": style["icon"],
            "color": style["color"],
            "rows": rows,
            "news": cat_news,
        })

    # Quiet tickers: no alerts across all categories
    all_tickers_with_alerts = {sym for sym, al in alerts.items() if al}
    all_tickers_with_news = set(news.get("tickers", {}).keys())
    active_tickers = all_tickers_with_alerts | all_tickers_with_news

    seen = set()
    for tickers in categories_config.values():
        for t in tickers:
            if t not in active_tickers and t not in seen:
                quiet_tickers.append(t)
                seen.add(t)

    sentiment, sentiment_text = _market_sentiment(indices)

    return template.render(
        run_date=run_date,
        run_time=run_time,
        indices=indices,
        sentiment=sentiment,
        sentiment_text=sentiment_text,
        macro_news=news.get("macro", []),
        categories=template_categories,
        quiet_tickers=quiet_tickers,
        market_summary=news.get("market_summary", ""),
    )
