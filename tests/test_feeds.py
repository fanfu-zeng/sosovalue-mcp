"""Offline MCP checks for v1 crypto, ETF and news tools."""

import pytest
from fastmcp import Client
from fastmcp.exceptions import ToolError

from sosovalue_mcp.server import create_server

pytestmark = pytest.mark.asyncio


class StubAPI:
    def __init__(self, data):
        self.calls = []
        self.data = data

    async def get(self, path, params=None):
        self.calls.append((path, {k: v for k, v in (params or {}).items() if v is not None}))
        return self.data


async def test_currency_lookup_returns_exact_matches_and_public_fields_only():
    api = StubAPI([
        {"currency_id": "41", "name": "Wrapped Bitcoin", "symbol": "WBTC"},
        {"currency_id": "42", "name": "Bitcoin", "symbol": "BTC", "note": "omit"},
        {"currency_id": "43", "name": "Other", "symbol": "BTC"},
    ])
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool("currency_list_currencies", {"query": " btc ", "limit": 1})
    assert api.calls == [("/v1/currencies", {})]
    assert result.structured_content["result"] == [
        {"currency_id": "42", "name": "Bitcoin", "symbol": "BTC"}
    ]


async def test_snapshot_preserves_precision_and_metadata_types():
    api = StubAPI({"price": "1.000000000000001", "marketcap_rank": 1, "note": "omit"})
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool("currency_get_market_snapshot", {"currency_id": "42"})
    assert api.calls == [("/v1/currencies/42/market-snapshot", {})]
    snapshot = result.structured_content
    assert snapshot["price"] == "1.000000000000001"
    assert snapshot["marketcap_rank"] == 1 and "note" not in snapshot


async def test_daily_bars_preserve_order_and_zero_timestamp():
    api = StubAPI([{"timestamp": 86400000, "close": "0.0001"}, {"timestamp": 0, "close": "0"}])
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool(
            "currency_get_klines",
            {"currency_id": "42", "interval": "1d", "start_time": 0, "limit": 501},
        )
    assert api.calls == [
        ("/v1/currencies/42/klines", {"interval": "1d", "start_time": 0, "limit": 500})
    ]
    assert [r["timestamp"] for r in result.structured_content["result"]] == [86400000, 0]


async def test_etf_list_normalizes_market():
    api = StubAPI([{"ticker": "ABC.HK", "exchange": "Example", "extra": "omit"}])
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool("etf_list_etfs", {"symbol": "sol", "country_code": "hk"})
    assert api.calls == [("/v1/etfs", {"symbol": "SOL", "country_code": "HK"})]
    fund = result.structured_content["result"][0]
    assert fund["ticker"] == "ABC.HK" and "extra" not in fund


@pytest.mark.parametrize(
    "tool, args, path, field",
    [
        ("etf_get_etf_history", {"etf_ticker": "ABC.HK"}, "/v1/etfs/ABC.HK/history", "net_inflow"),
        (
            "etf_get_etf_summary_history",
            {"symbol": "BTC", "country_code": "US"},
            "/v1/etfs/summary-history",
            "total_net_inflow",
        ),
    ],
)
async def test_fund_flows_keep_pending_and_reported_zero_distinct(tool, args, path, field):
    api = StubAPI([
        {"date": "2025-03-05", field: None},
        {"date": "2025-03-04", field: "0"},
    ])
    dates = {"start_date": "2025-03-04", "end_date": "2025-03-05"}
    async with Client(create_server(api=api)) as client:
        result = await client.call_tool(tool, {**args, **dates, "limit": 301})
    filters = {k: v for k, v in args.items() if k != "etf_ticker"}
    assert api.calls == [(path, {**filters, **dates, "limit": 300})]
    assert [r[field] for r in result.structured_content["result"]] == [None, "0"]


@pytest.mark.parametrize(
    "tool, args, path, size",
    [
        ("news_get_news_feed", {"currency_id": "42", "start_time": 0}, "/v1/news", 100),
        ("news_get_hot_news", {"end_time": 1000}, "/v1/news/hot", 100),
        ("news_search_news", {"keyword": "x" * 100}, "/v1/news/search", 50),
    ],
)
async def test_news_order_attribution_deduplication_and_paging(tool, args, path, size):
    article = {
        "id": 42,
        "title": '<span class="hit">ABC</span>',
        "source_link": "https://example.org/story",
        "author": "Reporter",
        "release_time": 1000,
        "extra": "omit",
    }
    api = StubAPI({
        "list": [article, article, {"content": "A < B"}, {"title": None}],
        "page": 2,
        "page_size": size,
        "total": 250,
    })
    params = {**args, "page": 2, "page_size": size}
    async with Client(create_server(api=api)) as client:
        output = (await client.call_tool(tool, params)).structured_content
    assert api.calls == [(path, {**params, "language": "en"})]
    assert (output["page"], output["page_size"], output["total"]) == (2, size, 250)
    first, second, third = output["list"]
    assert first["title"] == "ABC" and first["id"] == "42" and "extra" not in first
    for key in ("source_link", "author", "release_time"):
        assert first[key] == article[key]
    assert second["content"] == "A < B" and third["title"] is None
    assert "<span" in article["title"]


@pytest.mark.parametrize(
    "tool, args",
    [
        ("currency_list_currencies", {"query": " "}),
        ("currency_get_market_snapshot", {"currency_id": "../42"}),
        ("currency_get_klines", {"currency_id": "42", "interval": "1h"}),
        ("etf_list_etfs", {"symbol": "BTC", "country_code": "XX"}),
        ("etf_list_etfs", {"symbol": "DOGE", "country_code": "HK"}),
        ("etf_get_etf_history", {"etf_ticker": "ABC%2fDEF"}),
        ("etf_get_etf_history", {"etf_ticker": "ABC", "start_date": "2025-02-29"}),
        ("news_get_hot_news", {"page_size": 101}),
        ("news_get_news_feed", {"start_time": 2, "end_time": 1}),
        ("news_get_news_feed", {"language": "unknown"}),
        ("news_search_news", {"keyword": "X", "page_size": 51}),
        ("news_search_news", {"keyword": " "}),
        ("news_search_news", {"keyword": "x" * 101}),
    ],
)
async def test_bad_feed_arguments_never_call_api(tool, args):
    api = StubAPI(None)
    async with Client(create_server(api=api)) as client:
        with pytest.raises(ToolError):
            await client.call_tool(tool, args)
    assert api.calls == []
