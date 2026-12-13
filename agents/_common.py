"""Shared helpers for building the user message the agents receive."""

from __future__ import annotations

import margin
from models import RawProductData


def data_notes(raw: RawProductData) -> str:
    """Short, factual notes that stop the model from misreading ambiguous fields.

    Seen in a live run: with price_usd and supplier_cost_usd both present, a model
    concluded "cost equals retail price, zero margin" and raised a false 'fatal margin'
    red flag. price_usd is what the supplier listing costs the dropshipper; the selling
    price is simply not known.
    """
    lines = [
        "- price_usd (and supplier_cost_usd, if present) is the SUPPLIER listing price, i.e. the "
        "dropshipper's COST. It is NOT a retail price; the selling price is not known.",
        "- A field that is missing or null means no data was found. It is not evidence either way.",
    ]
    est = margin.estimate_margin(raw.price_usd)
    if est:
        lines.append(
            f"- A rule-of-thumb calculator (not scraped competitor pricing) suggests a retail price "
            f"of about ${est['suggested_retail_usd']}, i.e. roughly ${est['estimated_margin_usd']} "
            f"({est['estimated_margin_pct']}%) before ad spend and returns. Treat it as an estimate."
        )
    return "DATA NOTES:\n" + "\n".join(lines)


def product_block(raw: RawProductData) -> str:
    """The raw product JSON followed by the data notes."""
    return f"{raw.model_dump_json(indent=2)}\n\n{data_notes(raw)}"
