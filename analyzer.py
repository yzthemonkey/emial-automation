"""
analyzer.py — LLM-powered significance analysis for news items and stock moves.
Uses MiniMax API (OpenAI-compatible) via batched API calls.
Requires MINIMAX_API_KEY in credentials.env.
"""

import json
import logging
import os
import re

from openai import OpenAI
from dotenv import load_dotenv

logger = logging.getLogger(__name__)

MINIMAX_BASE_URL = "https://api.minimaxi.chat/v1"
MODEL = "MiniMax-M2.7"
MAX_TOKENS = 4096
BATCH_SIZE = 12
SIGNIFICANT_ALERT_TYPES = {"price_move"}


def _get_client() -> OpenAI | None:
    env_path = os.path.join(os.path.dirname(__file__), "credentials.env")
    load_dotenv(env_path)
    api_key = os.getenv("MINIMAX_API_KEY", "").strip()
    if not api_key:
        logger.warning("MINIMAX_API_KEY not set in credentials.env — skipping AI analysis.")
        return None
    return OpenAI(api_key=api_key, base_url=MINIMAX_BASE_URL)


def _is_significant_alert(alert: dict) -> bool:
    return alert.get("type") in SIGNIFICANT_ALERT_TYPES and alert.get("severity") == "high"


def _build_prompt(items: list[dict]) -> str:
    lines = []
    for i, item in enumerate(items):
        lines.append(f'{i}: {json.dumps(item["text"])}')
    items_json = "\n".join(lines)
    return (
        "You are a concise financial analyst. For each numbered item below, write exactly "
        "ONE sentence (max 25 words) explaining its market significance. "
        "Respond ONLY with a valid JSON array of strings, one per item, in the same order. "
        "No markdown fences, no extra text.\n\n"
        f"{items_json}"
    )


def _strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL).strip()


def _strip_fences(text: str) -> str:
    text = re.sub(r"^```[a-z]*\n?", "", text.strip())
    text = re.sub(r"\n?```$", "", text.strip())
    return text.strip()


def _call_api(client: OpenAI, items: list[dict]) -> list[str] | None:
    """Call API for a batch of items. Returns list of analysis strings or None on failure."""
    prompt = _build_prompt(items)
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=MAX_TOKENS,
        )
        raw = resp.choices[0].message.content or ""
        raw = _strip_think(raw)
        raw = _strip_fences(raw)
        parsed = json.loads(raw)
        if isinstance(parsed, list) and len(parsed) == len(items):
            return [str(s) for s in parsed]
        logger.warning(f"API returned {len(parsed)} items for {len(items)} inputs")
        return None
    except json.JSONDecodeError as e:
        logger.warning(f"JSON parse error in batch of {len(items)}: {e}")
        return None
    except Exception as e:
        logger.warning(f"API call failed for batch of {len(items)}: {e}")
        return None


def _call_with_retry(client: OpenAI, items: list[dict]) -> list[str]:
    """Call API with retry-as-halves fallback on parse failure."""
    result = _call_api(client, items)
    if result is not None:
        return result

    if len(items) <= 1:
        logger.warning(f"Single item failed, skipping: {items[0]['text'][:60]}")
        return [""] * len(items)

    # Split in half and retry each half
    mid = len(items) // 2
    left = _call_with_retry(client, items[:mid])
    right = _call_with_retry(client, items[mid:])
    return left + right


def _call_market_summary(client: OpenAI, top_macro: list[dict]) -> str:
    """Generate a 3-5 sentence market summary paragraph from top macro headlines."""
    headlines = "\n".join(f"- {item['title']}" for item in top_macro[:5])
    prompt = (
        "You are a concise financial analyst. Based on today's top market headlines below, "
        "write a 3-5 sentence paragraph summarizing the overall market environment, key risk/reward cues, "
        "and potential near-term directional moves. Output ONLY the paragraph — no labels, no bullet points, no markdown.\n\n"
        f"Headlines:\n{headlines}"
    )
    try:
        resp = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=512,
        )
        raw = resp.choices[0].message.content or ""
        return _strip_think(raw).strip()
    except Exception as e:
        logger.warning(f"Market summary call failed: {e}")
        return ""


def analyze_news(
    macro_news: list[dict],
    category_news: dict[str, list[dict]],
    ticker_news: dict[str, list[dict]],
    alerts: dict[str, list[dict]],
    quotes: dict,
) -> dict:
    """
    Runs LLM analysis on news items and high-severity alerts.

    Returns a dict with the same keys as news plus enriched alerts:
    {
        "macro": [...],              # items now have .analysis field
        "categories": {...},
        "tickers": {...},
        "alerts": {...},             # high-severity alerts now have .analysis field
        "market_summary": "...",
    }
    """
    client = _get_client()

    result = {
        "macro": macro_news,
        "categories": category_news,
        "tickers": ticker_news,
        "alerts": alerts,
        "market_summary": "",
    }

    if client is None:
        return result

    # ── Collect items to analyze ──────────────────────────────────────────────
    items = []  # list of {"key": ..., "text": ...}

    # All macro news
    for i, item in enumerate(macro_news):
        items.append({"key": ("macro", i), "text": item["title"]})

    # Top-1 per category
    for cat, cat_items in category_news.items():
        for i, item in enumerate(cat_items[:1]):
            items.append({"key": ("category", cat, i), "text": item["title"]})

    # Ticker news for movers
    for ticker, t_items in ticker_news.items():
        for i, item in enumerate(t_items):
            items.append({"key": ("ticker", ticker, i), "text": item["title"]})

    # High-severity alerts
    for symbol, sym_alerts in alerts.items():
        for i, alert in enumerate(sym_alerts):
            if _is_significant_alert(alert):
                text = (
                    f"{symbol}: {alert.get('type', '')} — "
                    f"{alert.get('detail', alert.get('message', ''))}"
                )
                items.append({"key": ("alert", symbol, i), "text": text})

    logger.info(f"Running AI analysis on {len(items)} items in batches of {BATCH_SIZE}...")

    # ── Batch processing ──────────────────────────────────────────────────────
    analyses: list[str] = []
    for start in range(0, len(items), BATCH_SIZE):
        batch = items[start: start + BATCH_SIZE]
        batch_num = start // BATCH_SIZE + 1
        total_batches = (len(items) + BATCH_SIZE - 1) // BATCH_SIZE
        logger.info(f"  Batch {batch_num}/{total_batches} ({len(batch)} items)...")
        batch_analyses = _call_with_retry(client, batch)
        analyses.extend(batch_analyses)

    # ── Attach analyses back to items ─────────────────────────────────────────
    for item, analysis in zip(items, analyses):
        if not analysis:
            continue
        key = item["key"]
        if key[0] == "macro":
            macro_news[key[1]]["analysis"] = analysis
        elif key[0] == "category":
            category_news[key[1]][key[2]]["analysis"] = analysis
        elif key[0] == "ticker":
            ticker_news[key[1]][key[2]]["analysis"] = analysis
        elif key[0] == "alert":
            alerts[key[1]][key[2]]["analysis"] = analysis

    # ── Market summary ────────────────────────────────────────────────────────
    if macro_news:
        logger.info("Generating market summary...")
        result["market_summary"] = _call_market_summary(client, macro_news)

    result["macro"] = macro_news
    result["categories"] = category_news
    result["tickers"] = ticker_news
    result["alerts"] = alerts

    return result
