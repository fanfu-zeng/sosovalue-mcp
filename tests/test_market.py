"""Exercise the market tools through an in-memory MCP session with synthetic responses."""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from sosovalue_mcp.server import create_server

pytestmark = pytest.mark.asyncio


class StubAPI:
    def __init__(self, data):
        self.calls = []
        self.response = {
            "code": 0,
            "data": data,
            "meta": {"currency": "USD"},
            "warnings": ["Synthetic example"],
        }

    async def get_envelope(self, path, params=None):
        self.calls.append((path, {k: v for k, v in (params or {}).items() if v is not None}))
        return self.response


@pytest.mark.parametrize(
    "tool, arguments, path, query",
    [
        (
            "resolve_instrument",
            {"query": " AAPL ", "limit": 51},
            "/v3/resolve",
            {"q": "AAPL", "limit": 50},
        ),
        ("get_quote", {"ref": "9007199254740993"}, "/v3/instruments/9007199254740993/quote", {}),
        ("get_quote", {"ref": "42", "layer": "listing"}, "/v3/listings/42/quote", {}),
        (
            "get_candles",
            {"ref": "42", "from_time": "2025-02-01", "to_time": "2025-03-01", "limit": 2500},
            "/v3/instruments/42/candles",
            {
                "from": "2025-02-01",
                "to": "2025-03-01",
                "interval": "1d",
                "order": "desc",
                "limit": 2000,
            },
        ),
        (
            "get_company_profile",
            {"ref": "AAPL.US", "lang": "en"},
            "/v3/parties/AAPL.US/profile",
            {"lang": "en"},
        ),
        (
            "get_earnings",
            {"ref": "AAPL.US", "to_time": "2025-03-31", "limit": 4},
            "/v3/parties/AAPL.US/earnings",
            {"to": "2025-03-31", "limit": 4},
        ),
    ],
)
async def test_market_envelope_and_routes(tool, arguments, path, query):
    api = StubAPI({"value": "4.0000000000000001", "missing": None})
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool("market_data_" + tool, arguments)
    assert api.calls == [(path, query)]
    assert result.structured_content == api.response


@pytest.mark.parametrize(
    "count, more, expected_more", [(2, False, True), (1, True, True), (1, False, False)]
)
async def test_financials_historical_cutoff_and_pagination(count, more, expected_more):
    rows = [{"line_items": {"diluted_eps": eps}} for eps in ("0", None)][:count]
    api = StubAPI({"statements": rows, "has_more": more, "count": count})
    query = {
        "statement": "income",
        "period": "quarterly",
        "known_as_of": "2025-03-31",
        "limit": 1,
    }
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool("market_data_get_financials", {"ref": "AAPL.US", **query})
    assert api.calls == [("/v3/parties/AAPL.US/financials", query)]
    assert result.structured_content == {
        **api.response,
        "data": {"statements": rows[:1], "count": 1, "has_more": expected_more},
    }
    assert len(api.response["data"]["statements"]) == count


@pytest.mark.parametrize(
    "window, expected, more",
    [
        ({"from_time": "2025-03-31", "to_time": "2025-06-30"}, [1, 2], False),
        ({"to_time": "2025-06-30", "limit": 1}, [1], True),
        ({"from_time": "2025-09-30"}, [0], False),
        ({"to_time": "2024-12-31"}, [], False),
    ],
)
async def test_statement_window_precedes_limit_and_preserves_metadata(window, expected, more):
    # The upstream financials endpoint can return the entire history for a narrow window.
    rows = [
        {"fiscal_date": day, "reported_at": "2025-10-31"}
        for day in ("2025-09-30", "2025-06-30", "2025-03-31")
    ]
    api = StubAPI({"statements": rows, "count": len(rows), "currency": "USD"})
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool(
            "market_data_get_financials", {"ref": "AAPL.US", "statement": "income", **window}
        )
    assert api.calls == [("/v3/parties/AAPL.US/financials", {"statement": "income"})]
    assert result.structured_content == {
        **api.response,
        "data": {
            "statements": [rows[i] for i in expected], "currency": "USD",
            "count": len(expected), "has_more": more,
        },
    }
    assert api.response["data"]["count"] == 3


@pytest.mark.parametrize("row", [{}, {"fiscal_date": "2025-02-29"}, None])
async def test_window_rejects_unusable_fiscal_dates(row):
    api = StubAPI({"statements": [row]})
    async with Client(create_server(api=api)) as client:
        with pytest.raises(ToolError):
            await client.call_tool(
                "market_data_get_financials", {"ref": "AAPL.US", "from_time": "2024-12-31"}
            )


@pytest.mark.parametrize(
    "tool, arguments",
    [
        ("resolve_instrument", {"query": "  "}),
        ("get_quote", {"ref": "42", "layer": "listing", "venue": "XNAS"}),
        ("get_quote", {"ref": "42", "layer": "other"}),
        ("get_candles", {"ref": "42", "interval": ""}),
        ("get_candles", {"ref": "42", "layer": "listing", "venue": "XNAS"}),
        ("get_earnings", {"ref": "AAPL.US", "limit": 0}),
        ("get_financials", {"ref": "AAPL.US", "limit": -1}),
        ("get_candles", {"ref": "42", "order": "random"}),
        ("get_financials", {"ref": "AAPL.US", "known_as_of": "2025-02-29"}),
        ("get_financials", {"ref": "AAPL.US", "from_time": "2025-02-29"}),
        ("get_financials", {"ref": "AAPL.US", "to_time": "20250101"}),
        ("get_financials", {"ref": "AAPL.US", "from_time": "2025-02-01", "to_time": "2025-01-31"}),
        ("get_financials", {"ref": "AAPL.US", "period": "daily"}),
        ("get_company_profile", {"ref": " "}),
        ("get_company_profile", {"ref": "../other"}),
    ],
)
async def test_invalid_market_arguments_stop_before_lookup(tool, arguments):
    api = StubAPI({})
    async with Client(create_server(api=api)) as client:
        with pytest.raises(ToolError):
            await client.call_tool("market_data_" + tool, arguments)
    assert api.calls == []
