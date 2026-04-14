#!/usr/bin/env python3
"""
main.py — Daily Market Intelligence Digest orchestrator.

Run manually:  python3 main.py
Run dry-run:   python3 main.py --dry-run    (prints HTML, skips email)
"""

import argparse
import json
import logging
import os
import sys
import time

# ── Logging setup ──────────────────────────────────────────────────────────────
os.makedirs(os.path.join(os.path.dirname(__file__), "logs"), exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(os.path.join(os.path.dirname(__file__), "logs", "digest.log")),
    ],
)
logger = logging.getLogger(__name__)


def load_config() -> dict:
    config_path = os.path.join(os.path.dirname(__file__), "config.json")
    with open(config_path) as f:
        return json.load(f)


def run(dry_run: bool = False):
    logger.info("=" * 60)
    logger.info("Starting Daily Market Digest")

    config = load_config()
    categories = config["categories"]

    # ── 1. Collect all unique tickers ─────────────────────────────────────────
    from data_fetcher import fetch_all_tickers, fetch_price_history, fetch_quote, fetch_options_iv, fetch_index_data

    all_symbols = fetch_all_tickers(categories)
    logger.info(f"Fetching data for {len(all_symbols)} unique tickers...")

    # ── 2. Fetch price history for all tickers ────────────────────────────────
    price_data = {}
    for symbol in all_symbols:
        logger.info(f"  Fetching {symbol}...")
        df = fetch_price_history(symbol)
        if not df.empty:
            price_data[symbol] = df

    # ── 3. Fetch quotes (current price, change%, volume) ──────────────────────
    quotes = {}
    for symbol in all_symbols:
        q = fetch_quote(symbol)
        if q:
            quotes[symbol] = q

    # ── 4. Fetch options IV ───────────────────────────────────────────────────
    logger.info("Fetching options IV...")
    iv_data = {}
    for symbol in all_symbols:
        iv = fetch_options_iv(symbol)
        iv_data[symbol] = iv  # may be None

    # ── 5. Fetch index data ───────────────────────────────────────────────────
    logger.info("Fetching market indices...")
    indices = fetch_index_data(config.get("indices", []), config.get("index_names", {}))

    # ── 6. Run volatility analysis and generate alerts ────────────────────────
    from volatility import analyze_ticker, check_alerts

    vol_data = {}
    alerts = {}
    for symbol in all_symbols:
        df = price_data.get(symbol)
        if df is None or df.empty:
            continue
        vol_data[symbol] = analyze_ticker(symbol, df, iv_data.get(symbol), config)
        alerts[symbol] = check_alerts(symbol, quotes.get(symbol, {}), df, iv_data.get(symbol), config)

    # Identify movers (tickers with price or volume alerts) for extra news fetch
    movers = {
        sym for sym, al in alerts.items()
        if any(a["type"] in ("price_move", "unusual_volume") for a in al)
    }
    logger.info(f"Notable movers today: {movers or 'none'}")

    # ── 7. Fetch news (uses alerts to filter significant movers) ──────────────
    logger.info("Fetching news...")
    from news_fetcher import fetch_all_news
    max_movers = config.get("news_max_movers", 3)
    news = fetch_all_news(config, alerts, max_movers=max_movers)

    # ── 8. AI analysis ────────────────────────────────────────────────────────
    logger.info("Running AI analysis on news and alerts...")
    from analyzer import analyze_news
    news = analyze_news(
        macro_news=news.get("macro", []),
        category_news=news.get("categories", {}),
        ticker_news=news.get("tickers", {}),
        alerts=alerts,
        quotes=quotes,
    )

    # ── 9. Build HTML email ───────────────────────────────────────────────────
    logger.info("Building email...")
    from email_builder import build_email
    # Use the enriched alerts returned by analyze_news (they now have .analysis fields)
    enriched_alerts = news.pop("alerts", alerts)

    html = build_email(
        categories_config=categories,
        quotes=quotes,
        vol_data=vol_data,
        alerts=enriched_alerts,
        news=news,
        indices=indices,
        config=config,
    )

    if dry_run:
        output_path = os.path.join(os.path.dirname(__file__), "logs", "digest_preview.html")
        with open(output_path, "w") as f:
            f.write(html)
        logger.info(f"Dry run: HTML saved to {output_path} (no email sent)")
        return

    # ── 9. Send email ─────────────────────────────────────────────────────────
    from email_sender import send_email
    recipient = config.get("email", "")
    success = send_email(html, recipient)

    if success:
        logger.info(f"Digest delivered to {recipient}")
    else:
        logger.error("Failed to send digest email — check logs above for details")
        sys.exit(1)

    logger.info("Done.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Daily Market Intelligence Digest")
    parser.add_argument("--dry-run", action="store_true", help="Save HTML to logs/ instead of sending email")
    args = parser.parse_args()
    run(dry_run=args.dry_run)
