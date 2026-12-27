"""Read-only market tools. Keep v3 resolution, pagination and warning metadata."""

from datetime import date
from typing import Annotated, Any, Literal

from fastmcp import FastMCP
from pydantic import Field

from .client import READ_ONLY, MarketAPI, segment

Envelope = dict[str, Any]
Layer = Literal["instrument", "listing"]
PositiveLimit = Annotated[int, Field(ge=1)]
MAX_ROWS = 2000


def _price_path(ref: str, layer: Layer, venue: str | None) -> str:
    if layer == "listing" and venue is not None:
        raise ValueError("A listing already specifies its venue. Omit venue or use an instrument.")
    collection = {"instrument": "instruments", "listing": "listings"}[layer]
    return f"/v3/{collection}/{segment(ref)}"


def _window(start: str | None, end: str | None, limit: int | None) -> dict[str, Any]:
    return {"from": start, "to": end, "limit": min(limit, MAX_ROWS) if limit is not None else None}


def _calendar_date(value: str) -> date:
    """Require an exact calendar date for both request bounds and statement rows."""
    parsed = date.fromisoformat(value)
    if parsed.isoformat() != value:
        raise ValueError("Expected a calendar date in YYYY-MM-DD format.")
    return parsed


def _statement_page(
    response: Envelope, start: date | None, end: date | None, limit: int | None
) -> Envelope:
    """Apply fiscal bounds before truncation while preserving upstream warnings and paging."""
    data = response.get("data")
    if data is None or (start is None and end is None and limit is None):
        return response
    rows = data.get("statements") if isinstance(data, dict) else None
    if not isinstance(rows, list):
        raise ValueError("Expected a list of financial statements.")
    if start is not None or end is not None:
        selected = []
        for row in rows:
            if not isinstance(row, dict) or not isinstance(row.get("fiscal_date"), str):
                raise ValueError("Expected a fiscal date for every statement.")
            day = _calendar_date(row["fiscal_date"])
            if (start is None or start <= day) and (end is None or day <= end):
                selected.append(row)
        rows = selected
    page = rows[:limit]
    return {
        **response,
        "data": {
            **data,
            "statements": page,
            "count": len(page),
            "has_more": len(rows) > len(page) or bool(data.get("has_more")),
        },
    }


def register(server: FastMCP, api: MarketAPI) -> None:
    """Register six explicit GET operations with no general-purpose request tool."""

    @server.tool(
        name="market_data_resolve_instrument",
        description=(
            "Search for a security by English name or ticker fragment in `query`. Confirm the "
            "market and listing before selecting a result. For a quote or candles, use the "
            "matching instrument ID as a string."
        ),
        annotations=READ_ONLY,
    )
    async def resolve_instrument(query: str, limit: PositiveLimit = 10) -> Envelope:
        if not query.strip():
            raise ValueError("Enter a ticker or company name.")
        return await api.get_envelope(
            "/v3/resolve", params={"q": query.strip(), "limit": min(50, limit)}
        )

    @server.tool(
        name="market_data_get_quote",
        description=(
            "Get a quote for a resolved instrument or listing. Supply its ID as `ref` and "
            "match `layer` to the chosen ID. Report the venue and timestamp when available."
        ),
        annotations=READ_ONLY,
    )
    async def get_quote(
        ref: str,
        layer: Layer = "instrument",
        venue: str | None = None,
        fx: str | None = None,
    ) -> Envelope:
        return await api.get_envelope(
            f"{_price_path(ref, layer, venue)}/quote", params={"venue": venue, "fx": fx}
        )

    @server.tool(
        name="market_data_get_candles",
        description=(
            "Fetch daily or intraday price bars for `ref`. Specify `interval` and the relevant "
            "trading `session` when comparing event windows. Preserve adjustment settings, "
            "warnings and provisional flags."
        ),
        annotations=READ_ONLY,
    )
    async def get_candles(
        ref: str,
        layer: Layer = "instrument",
        interval: str = "1d",
        from_time: str | None = None,
        to_time: str | None = None,
        order: Literal["asc", "desc"] = "desc",
        limit: PositiveLimit | None = None,
        price_type: str | None = None,
        adjust: str | None = None,
        adjust_scope: str | None = None,
        venue: str | None = None,
        session: str | None = None,
        currency: str | None = None,
        fx: str | None = None,
    ) -> Envelope:
        if not interval.strip():
            raise ValueError("Specify a candle interval, such as 1d.")
        return await api.get_envelope(
            f"{_price_path(ref, layer, venue)}/candles",
            params={
                **_window(from_time, to_time, limit),
                "interval": interval,
                "order": order,
                "price_type": price_type,
                "adjust": adjust,
                "adjust_scope": adjust_scope,
                "venue": venue,
                "session": session,
                "currency": currency,
                "fx": fx,
            },
        )

    @server.tool(
        name="market_data_get_company_profile",
        description=(
            "Look up an issuer profile. For a US company, use the confirmed ticker with a "
            ".US suffix in `ref`, such as AAPL.US."
        ),
        annotations=READ_ONLY,
    )
    async def get_company_profile(ref: str, lang: str | None = None) -> Envelope:
        return await api.get_envelope(
            f"/v3/parties/{segment(ref)}/profile", params={"lang": lang}
        )

    @server.tool(
        name="market_data_get_earnings",
        description=(
            "Fetch reported earnings and estimates for an issuer, such as AAPL.US in `ref`. "
            "Date bounds refer to fiscal periods. Use report_date and before_after_market "
            "for event studies. Distinguish missing actuals from zero."
        ),
        annotations=READ_ONLY,
    )
    async def get_earnings(
        ref: str,
        from_time: str | None = None,
        to_time: str | None = None,
        limit: PositiveLimit | None = None,
    ) -> Envelope:
        return await api.get_envelope(
            f"/v3/parties/{segment(ref)}/earnings",
            params=_window(from_time, to_time, limit),
        )

    @server.tool(
        name="market_data_get_financials",
        description=(
            "Fetch issuer financial statements using `ref`. Match `statement` and `period` "
            "across comparisons. Use inclusive YYYY-MM-DD bounds from_time and to_time on "
            "fiscal_date. Use known_as_of (YYYY-MM-DD) to exclude later first disclosures. "
            "Restatements can still appear under earlier dates. Preserve API warnings."
        ),
        annotations=READ_ONLY,
    )
    async def get_financials(
        ref: str,
        statement: Literal["income", "balance", "cashflow"] | None = None,
        period: Literal["yearly", "quarterly"] | None = None,
        known_as_of: str | None = None,
        from_time: str | None = None,
        to_time: str | None = None,
        limit: PositiveLimit | None = None,
    ) -> Envelope:
        if known_as_of is not None:
            _calendar_date(known_as_of)
        start = _calendar_date(from_time) if from_time is not None else None
        end = _calendar_date(to_time) if to_time is not None else None
        if start is not None and end is not None and start > end:
            raise ValueError("from_time must be on or before to_time.")
        size = min(limit, MAX_ROWS) if limit is not None else None
        # The API can ignore from/to. An upstream limit could hide matching older periods.
        params: dict[str, Any] = {"statement": statement, "period": period, "known_as_of": known_as_of}
        if start is None and end is None and size is not None:
            params["limit"] = size
        response = await api.get_envelope(
            f"/v3/parties/{segment(ref)}/financials", params=params
        )
        return _statement_page(response, start, end, size)
