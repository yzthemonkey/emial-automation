"""
news_fetcher.py — Fetches market-moving news via free RSS feeds.

Sources:
  - Google News RSS (per-query and per-ticker)
  - Yahoo Finance RSS (per-ticker)

All items filtered to last 24 hours, deduplicated by normalized title.
"""

import time
import logging
import re
import unicodedata
from datetime import datetime, timezone, timedelta
from urllib.parse import quote_plus

import feedparser

logger = logging.getLogger(__name__)

# How far back to look for news
NEWS_WINDOW_HOURS = 24


def _google_news_rss(query: str) -> str:
    return f"https://news.google.com/rss/search?q={quote_plus(query)}&hl=en-US&gl=US&ceid=US:en"


def _yahoo_finance_rss(ticker: str) -> str:
    return f"https://feeds.finance.yahoo.com/rss/2.0/headline?s={ticker}&region=US&lang=en-US"


def _normalize_title(title: str) -> str:
    """Lowercase, strip punctuation and extra whitespace for dedup comparison."""
    title = unicodedata.normalize("NFKD", title).lower()
    title = re.sub(r"[^\w\s]", "", title)
    return re.sub(r"\s+", " ", title).strip()


def _parse_published(entry) -> datetime | None:
    """Parse the published_parsed struct_time from a feedparser entry."""
    try:
        if hasattr(entry, "published_parsed") and entry.published_parsed:
            return datetime(*entry.published_parsed[:6], tzinfo=timezone.utc)
    except Exception:
        pass
    return None


def _fetch_feed(url: str, max_age_hours: int = NEWS_WINDOW_HOURS) -> list[dict]:
    """
    Fetches a single RSS feed and returns items published within max_age_hours.
    Returns [] on any error — news failure should never block email delivery.
    """
    cutoff = datetime.now(timezone.utc) - timedelta(hours=max_age_hours)
    try:
        feed = feedparser.parse(url)
        items = []
        for entry in feed.entries:
            pub = _parse_published(entry)
            # If no publish time available, include it anyway (better safe than miss)
            if pub and pub < cutoff:
                continue
            title = getattr(entry, "title", "").strip()
            link = getattr(entry, "link", "").strip()
            source = getattr(feed.feed, "title", "Unknown Source")
            if title and link:
                items.append({
                    "title": title,
                    "link": link,
                    "source": source,
                    "published": pub,
                    "published_str": pub.strftime("%b %d %H:%M UTC") if pub else "recent",
                    "_norm_title": _normalize_title(title),
                })
        return items
    except Exception as e:
        logger.warning(f"Failed to fetch RSS feed {url}: {e}")
        return []


def _dedup_items(items: list[dict], seen_titles: set) -> list[dict]:
    """Remove items whose normalized title is already in seen_titles. Updates seen_titles."""
    unique = []
    for item in items:
        norm = item["_norm_title"]
        # Substring dedup: skip if this title contains or is contained by a seen title
        is_dup = False
        for seen in seen_titles:
            if norm in seen or seen in norm:
                is_dup = True
                break
        if not is_dup:
            unique.append(item)
            seen_titles.add(norm)
    return unique


def _sort_items(items: list[dict]) -> list[dict]:
    """Sort by published time, most recent first. Items without time go last."""
    return sorted(items, key=lambda x: x["published"] or datetime.min.replace(tzinfo=timezone.utc), reverse=True)


def fetch_macro_news(queries: list[str], max_items: int = 5) -> list[dict]:
    """
    Fetches broad market-moving macro news across multiple queries.
    Returns up to max_items deduplicated, sorted by recency.
    """
    all_items = []
    seen_titles: set = set()

    for query in queries:
        url = _google_news_rss(query)
        items = _fetch_feed(url)
        deduped = _dedup_items(items, seen_titles)
        all_items.extend(deduped)
        time.sleep(0.2)

    all_items = _sort_items(all_items)
    return all_items[:max_items]


def fetch_category_news(category: str, queries: list[str], max_items: int = 3) -> list[dict]:
    """
    Fetches news relevant to a specific category (e.g. Chinese Tech, AI Infrastructure).
    """
    all_items = []
    seen_titles: set = set()

    for query in queries:
        url = _google_news_rss(query)
        items = _fetch_feed(url)
        deduped = _dedup_items(items, seen_titles)
        all_items.extend(deduped)
        time.sleep(0.2)

    all_items = _sort_items(all_items)
    return all_items[:max_items]


def fetch_ticker_news(ticker: str, max_items: int = 3) -> list[dict]:
    """
    Fetches ticker-specific news from Google News and Yahoo Finance RSS.
    Called only for tickers with notable price moves.
    """
    all_items = []
    seen_titles: set = set()

    sources = [
        _google_news_rss(f"{ticker} stock"),
        _yahoo_finance_rss(ticker),
    ]
    for url in sources:
        items = _fetch_feed(url)
        deduped = _dedup_items(items, seen_titles)
        all_items.extend(deduped)
        time.sleep(0.2)

    all_items = _sort_items(all_items)
    return all_items[:max_items]


def fetch_all_news(config: dict, alerts: dict, max_movers: int = 3) -> dict:
    """
    Master function: fetches all news needed for the digest.

    alerts: full alerts dict {symbol: [alert_dict]} — used to filter significant movers
    max_movers: maximum number of movers to fetch ticker news for (default 3)

    Returns:
    {
        "macro": [...],
        "categories": {"Mega 7": [...], "Chinese Tech": [...], ...},
        "tickers": {"NVDA": [...], ...}  # only for significant movers
    }
    """
    result = {"macro": [], "categories": {}, "tickers": {}}

    # Filter significant movers: high-severity price_move or vol_zscore alerts
    significant_movers = set()
    for ticker, ticker_alerts in alerts.items():
        for alert in ticker_alerts:
            if alert["type"] == "price_move" and alert["severity"] == "high":
                significant_movers.add(ticker)
                break
            if alert["type"] == "vol_zscore" and alert["severity"] == "high":
                significant_movers.add(ticker)
                break

    # Limit to max_movers (take first few by order in config, roughly)
    all_movers_sorted = list(significant_movers)[:max_movers]

    # Macro news
    logger.info("Fetching macro news...")
    result["macro"] = fetch_macro_news(
        config.get("macro_news_queries", []),
        max_items=config.get("news_max_macro", 5),
    )

    # Per-category news
    cat_queries = config.get("category_news_queries", {})
    max_cat = config.get("news_max_per_category", 3)
    for category, queries in cat_queries.items():
        logger.info(f"Fetching news for category: {category}")
        result["categories"][category] = fetch_category_news(category, queries, max_items=max_cat)

    # Per-ticker news for significant movers only
    for ticker in all_movers_sorted:
        logger.info(f"Fetching ticker news for mover: {ticker}")
        result["tickers"][ticker] = fetch_ticker_news(ticker, max_items=3)

    return result
