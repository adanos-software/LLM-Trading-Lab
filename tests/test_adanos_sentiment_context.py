import sys
import json
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
import requests


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from Experiments.multi_model_ipo.prompt_orchestration import main_functions as get_prompt_data
from Experiments.multi_model_ipo.prompt_orchestration.get_prompt_data import fetching
from Experiments.multi_model_ipo.prompt_orchestration import prompt_models
from Experiments.multi_model_ipo.prompts import daily_prompt, deep_research_prompt


@pytest.fixture(autouse=True)
def offline(monkeypatch):
    def reject_network(*args, **kwargs):
        raise AssertionError("Unexpected network request")

    monkeypatch.setattr(requests.sessions.Session, "request", reject_network)
    monkeypatch.setattr(get_prompt_data.yf, "Ticker", reject_network)
    monkeypatch.setattr(get_prompt_data, "ADANOS_API_KEY", "test-key")
    monkeypatch.setattr(fetching, "ADANOS_API_KEY", "test-key")


def response(payload, status=200):
    result = requests.Response()
    result.status_code = status
    result._content = json.dumps(payload).encode()
    return result


def test_adanos_sentiment_context_is_disabled_without_key(monkeypatch):
    monkeypatch.setattr(get_prompt_data, "ADANOS_API_KEY", None)

    output = get_prompt_data.get_adanos_sentiment_context(["AAPL"])

    assert "ADANOS_SENTIMENT_START" in output
    assert "ADANOS_API_KEY is not configured" in output
    assert "ADANOS_SENTIMENT_END" in output


def test_adanos_sentiment_context_formats_available_sources(monkeypatch):
    calls = []

    def fake_request(url, **kwargs):
        calls.append(url)
        if "/reddit/" in url:
            return response({
                "found": True,
                "sentiment_score": 0.31,
                "buzz_score": 64.2,
                "mentions": 42,
                "bullish_pct": 52,
                "bearish_pct": 17,
                "trend": "rising",
            })
        return response({"found": False})

    monkeypatch.setattr(fetching.session, "get", fake_request)

    output = get_prompt_data.get_adanos_sentiment_context(["aapl", "AAPL", "msft"])

    assert output == (
        "ADANOS_SENTIMENT_START\n"
        "TICKER=AAPL | SOURCE=reddit | SENTIMENT=0.31 | BUZZ=64.2 | MENTIONS=42 | BULLISH_PCT=52 | BEARISH_PCT=17 | TREND=rising\n"
        "TICKER=MSFT | SOURCE=reddit | SENTIMENT=0.31 | BUZZ=64.2 | MENTIONS=42 | BULLISH_PCT=52 | BEARISH_PCT=17 | TREND=rising\n"
        "ADANOS_SENTIMENT_END"
    )
    assert len(calls) == 8
    assert calls.count("https://api.adanos.com/reddit/stocks/v1/stock/AAPL") == 1


def test_adanos_request_uses_canonical_origin_and_explicit_utc_dates(monkeypatch):
    class Clock:
        @staticmethod
        def now(tz):
            assert tz == timezone.utc
            return datetime(2026, 12, 1, 0, 5, tzinfo=timezone.utc)

    monkeypatch.setattr(fetching, "datetime", Clock)
    calls = []

    def capture(url, **kwargs):
        calls.append((url, kwargs))
        return response({"found": True, "sentiment_score": 0})

    monkeypatch.setattr(fetching.session, "get", capture)
    output = get_prompt_data.get_adanos_sentiment_context(["AAPL"])

    assert [url for url, _ in calls] == [
        "https://api.adanos.com/reddit/stocks/v1/stock/AAPL",
        "https://api.adanos.com/x/stocks/v1/stock/AAPL",
        "https://api.adanos.com/news/stocks/v1/stock/AAPL",
        "https://api.adanos.com/polymarket/stocks/v1/stock/AAPL",
    ]
    for _, kwargs in calls:
        assert kwargs == {
            "params": {"from": "2026-11-25", "to": "2026-12-01"},
            "headers": {"X-API-Key": "test-key"},
            "timeout": 8,
        }
    assert output.count("SENTIMENT=0 |") == 4


def test_adanos_base_url_override(monkeypatch):
    monkeypatch.setattr(fetching, "ADANOS_API_BASE_URL", "http://localhost:8123/custom")
    calls = []

    def capture(url, **kwargs):
        calls.append(url)
        return response({"found": False})

    monkeypatch.setattr(fetching.session, "get", capture)
    assert get_prompt_data.get_adanos_sentiment_context(["AAPL"]) == "ADANOS_SENTIMENT_START\nADANOS_SENTIMENT_END"
    assert calls == [f"http://localhost:8123/custom/{source}/stocks/v1/stock/AAPL" for source in ("reddit", "x", "news", "polymarket")]


def test_adanos_polymarket_keeps_trades_and_nulls_distinct(monkeypatch):
    def capture(url, **kwargs):
        return response({"found": True, "sentiment_score": None, "trade_count": 14}) if "/polymarket/" in url else response({"found": False})

    monkeypatch.setattr(fetching.session, "get", capture)
    assert get_prompt_data.get_adanos_sentiment_context(["AAPL"]) == (
        "ADANOS_SENTIMENT_START\n"
        "TICKER=AAPL | SOURCE=polymarket | SENTIMENT=UNKNOWN | BUZZ=UNKNOWN | TRADES=14 | BULLISH_PCT=UNKNOWN | BEARISH_PCT=UNKNOWN | TREND=UNKNOWN\n"
        "ADANOS_SENTIMENT_END"
    )


@pytest.mark.parametrize("status", [401, 403, 404, 422, 429, 500, 503])
def test_adanos_http_failure_does_not_fabricate_rows(monkeypatch, status):
    monkeypatch.setattr(fetching.session, "get", lambda *a, **k: response({"detail": "unavailable"}, status))
    assert get_prompt_data.get_adanos_sentiment_context(["AAPL"]) == "ADANOS_SENTIMENT_START\nADANOS_SENTIMENT_END"


@pytest.mark.parametrize("failure", ["timeout", "connection", "json", "list", "null", "empty"])
def test_adanos_bad_response_is_optional(monkeypatch, failure):
    def capture(*args, **kwargs):
        if failure == "timeout":
            raise requests.Timeout()
        if failure == "connection":
            raise requests.ConnectionError()
        if failure == "json":
            result = response(None)
            result._content = b"not json"
            return result
        return response({"list": [], "null": None, "empty": {}}[failure])

    monkeypatch.setattr(fetching.session, "get", capture)
    assert get_prompt_data.get_adanos_sentiment_context(["AAPL"]) == "ADANOS_SENTIMENT_START\nADANOS_SENTIMENT_END"


def test_adanos_ticker_limit_and_empty_input(monkeypatch):
    calls = []

    def capture(url, **kwargs):
        calls.append(url)
        return response({"found": False})

    monkeypatch.setattr(fetching.session, "get", capture)
    assert get_prompt_data.get_adanos_sentiment_context([]) == "ADANOS_SENTIMENT_START\nNo eligible tickers supplied.\nADANOS_SENTIMENT_END"
    get_prompt_data.get_adanos_sentiment_context([None, " ", " aapl ", "AAPL", "msft", "ARM"], max_tickers=2)
    assert len(calls) == 8
    assert {url.rsplit("/", 1)[1] for url in calls} == {"AAPL", "MSFT"}


@pytest.mark.parametrize("mode", ["daily", "weekly"])
@pytest.mark.parametrize("enabled", [False, True])
def test_native_report_callers_keep_sentiment_within_their_universe(monkeypatch, mode, enabled):
    monkeypatch.setattr(get_prompt_data, "ADANOS_API_KEY", "test-key" if enabled else None)
    monkeypatch.setattr(fetching, "ADANOS_API_KEY", "test-key" if enabled else None)
    monkeypatch.setattr(daily_prompt, "get_macro_news", lambda: "MACRO_FIXTURE")
    monkeypatch.setattr(deep_research_prompt, "get_macro_news", lambda: "MACRO_FIXTURE")
    company = {
        "ticker": "ARM", "name": "Arm", "listing_date": "2026-06-01",
        "market_cap": 1_000_000_000, "price": 50, "atr": 1, "avg_volume": 1_000_000,
        "dollar_volume": 50_000_000, "mom_1m": 1, "mom_3m": 2, "sector": "Technology",
        "flags": [], "revenue": None, "net_income": None, "cash": None,
        "debt": None, "ocf": None, "description": "Fixture company",
    }
    monkeypatch.setattr(deep_research_prompt, "get_ipo_universe", lambda: [company])
    monkeypatch.setattr(get_prompt_data, "get_fmp_data", lambda ticker: {"profile": {"ipoDate": "2026-06-01"}, "quote": {"marketCap": 1_000_000_000}})
    monkeypatch.setattr(get_prompt_data, "get_market_data", lambda ticker: {"dollar_volume": 50_000_000})
    calls = []

    def capture(url, **kwargs):
        calls.append(url)
        return response({"found": True, "sentiment_score": 0.25, "mentions": 12}) if "/reddit/" in url else response({"found": False})

    monkeypatch.setattr(fetching.session, "get", capture)
    model_prompts = []

    def model_dispatch(text, model):
        assert model == "gpt-fixture"
        model_prompts.append(text)
        return "SYNTHETIC_REPORT"

    monkeypatch.setattr(prompt_models, "prompt_chatgpt", model_dispatch)
    libb = SimpleNamespace(
        run_date="2026-12-01", _model_path="multi_model_ipo/artifacts/gpt-fixture",
        portfolio=pd.DataFrame({"ticker": ["RDDT", "MSFT"]}),
        recent_execution_logs=lambda: pd.DataFrame(),
    )
    if mode == "daily":
        skeleton = daily_prompt.assemble_daily_prompt_skeleton()
        report, prompt = prompt_models.prompt_daily_report(skeleton, libb)
        allowed = {"RDDT", "MSFT"}
    else:
        skeleton = deep_research_prompt.assemble_deep_research_prompt_skeleton()
        report, prompt = prompt_models.prompt_deep_research(skeleton, libb)
        allowed = {"ARM", "RDDT", "MSFT"}

    assert report == "SYNTHETIC_REPORT"
    assert model_prompts == [prompt]
    assert "MACRO_FIXTURE" in prompt
    assert "{ADANOS_SENTIMENT_CONTEXT}" not in prompt
    assert "ADANOS_SENTIMENT_START" in prompt
    assert "BUY allowed only" in prompt
    if enabled:
        assert {url.rsplit("/", 1)[1] for url in calls} == allowed
        assert len(calls) == 4 * len(allowed)
        for ticker in allowed:
            assert f"TICKER={ticker} | SOURCE=reddit | SENTIMENT=0.25" in prompt
    else:
        assert calls == []
        assert "ADANOS_API_KEY is not configured" in prompt
