"""Tests for Wayfinder (flight search) and Pricewatch (price tracking)."""

from __future__ import annotations

import json

import httpx
import pytest

from openjarvis.core.registry import ToolRegistry
from openjarvis.travel import pricewatch as pw
from openjarvis.travel import wayfinder as wf

# -- Wayfinder ---------------------------------------------------------------


def test_resolve_iata_by_city_code_and_unknown():
    assert wf.resolve_iata("Tokyo") in {"HND", "NRT"}
    assert wf.resolve_iata("sea") == "SEA"
    assert wf.resolve_iata("London") == "LHR"
    assert wf.resolve_iata("OAK") == "OAK"  # unknown codes pass through
    assert wf.resolve_iata("") == ""
    # Country codes are for lookup, not for picking one airport.
    assert wf.resolve_iata("US") == "US"


def test_lookup_airports_by_country():
    codes = {a["code"] for a in wf.lookup_airports("in")}
    assert {"DEL", "BOM"} <= codes


def test_booking_links():
    links = wf.booking_links("SEA", "HND", "2027-01-10", "2027-01-20")
    assert "SEA" in links["google_flights"] and "returning" in links["google_flights"]
    assert links["kayak"].endswith("SEA-HND/2027-01-10/2027-01-20?sort=bestflight_a")
    assert links["skyscanner"].endswith("/sea/hnd/270110/270120/")


def test_search_without_keys_returns_links_only():
    res = wf.search_flights("Seattle", "Tokyo", "2027-01-10", env={})
    assert res["provider"] == wf.LINKS_ONLY
    assert res["offers"] == []
    assert res["origin"] == "SEA"
    assert "No fare API key" in wf.format_search(res)


def test_search_validates_dates():
    with pytest.raises(ValueError):
        wf.search_flights("SEA", "HND", "10/01/2027", env={})
    with pytest.raises(ValueError):
        wf.search_flights("SEA", "HND", "2027-01-10", "2027-01-01", env={})


def test_provider_order():
    assert wf.active_provider({"DUFFEL_API_KEY": "d", "SERPAPI_KEY": "s"}) == "serpapi"
    assert (
        wf.active_provider(
            {"AMADEUS_CLIENT_ID": "a", "AMADEUS_CLIENT_SECRET": "b", "SERPAPI_KEY": "s"}
        )
        == "amadeus"
    )
    assert wf.active_provider({"AMADEUS_CLIENT_ID": "a"}) == "links_only"


def _client(handler):
    return httpx.Client(transport=httpx.MockTransport(handler))


def test_amadeus_offers_parsed_and_sorted():
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/oauth2/token"):
            return httpx.Response(200, json={"access_token": "tok"})
        assert request.headers["Authorization"] == "Bearer tok"
        assert request.url.params["originLocationCode"] == "SEA"
        seg = {"carrierCode": "NH", "departure": {"at": "2027-01-10T11:00"}}
        return httpx.Response(
            200,
            json={
                "data": [
                    {
                        "price": {"total": "900.00", "currency": "USD"},
                        "itineraries": [{"duration": "PT11H", "segments": [seg]}],
                    },
                    {
                        "price": {"total": "650.50", "currency": "USD"},
                        "itineraries": [{"duration": "PT14H", "segments": [seg, seg]}],
                    },
                ]
            },
        )

    env = {"AMADEUS_CLIENT_ID": "a", "AMADEUS_CLIENT_SECRET": "b"}
    res = wf.search_flights(
        "SEA", "HND", "2027-01-10", env=env, client=_client(handler)
    )
    assert [o["price"] for o in res["offers"]] == [650.5, 900.0]
    assert res["offers"][0]["stops"] == 1
    assert res["api_error"] == ""


def test_serpapi_offers_parsed():
    def handler(request: httpx.Request) -> httpx.Response:
        assert request.url.params["engine"] == "google_flights"
        assert request.url.params["type"] == "2"
        return httpx.Response(
            200,
            json={
                "best_flights": [
                    {
                        "price": 420,
                        "total_duration": 600,
                        "flights": [
                            {
                                "airline": "ANA",
                                "departure_airport": {"time": "2027-01-10 11:00"},
                            }
                        ],
                    }
                ]
            },
        )

    res = wf.search_flights(
        "SEA", "HND", "2027-01-10", env={"SERPAPI_KEY": "k"}, client=_client(handler)
    )
    assert res["offers"][0]["carrier"] == "ANA"
    assert res["offers"][0]["price"] == 420.0


def test_duffel_filters_max_price():
    def handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        assert len(body["data"]["slices"]) == 2
        offers = [
            {"total_amount": "1200", "total_currency": "USD", "owner": {"name": "X"}},
            {"total_amount": "700", "total_currency": "USD", "owner": {"name": "Y"}},
        ]
        return httpx.Response(201, json={"data": {"offers": offers}})

    res = wf.search_flights(
        "SEA",
        "HND",
        "2027-01-10",
        "2027-01-20",
        max_price=1000,
        env={"DUFFEL_API_KEY": "k"},
        client=_client(handler),
    )
    assert [o["carrier"] for o in res["offers"]] == ["Y"]


def test_provider_error_keeps_links():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(401, json={"error": "bad key"})

    res = wf.search_flights(
        "SEA", "HND", "2027-01-10", env={"SERPAPI_KEY": "k"}, client=_client(handler)
    )
    assert res["offers"] == []
    assert res["api_error"].startswith("serpapi")
    assert "Live fares unavailable" in wf.format_search(res)
    assert "kayak.com" in wf.format_search(res)


# -- Pricewatch ----------------------------------------------------------------


@pytest.mark.parametrize(
    "html, price",
    [
        ('<meta property="product:price:amount" content="199.99">', 199.99),
        ('<meta content="49.50" property="og:price:amount">', 49.5),
        ('<script>{"offers": {"price": "1,299.00"}}</script>', 1299.0),
        ("<span>Now only $ 24.99!</span>", 24.99),
        ("<p>no price here</p>", None),
        ("", None),
    ],
)
def test_extract_price(html, price):
    assert pw.extract_price(html) == price


def test_fetch_page_blocks_private_urls():
    with pytest.raises(ValueError, match="Blocked"):
        pw.fetch_page("http://127.0.0.1/admin", client=_client(lambda r: None))
    with pytest.raises(ValueError, match="http"):
        pw.fetch_page("file:///etc/passwd", client=_client(lambda r: None))


def test_fetch_page_checks_redirect_hops(monkeypatch):
    import openjarvis.security.ssrf as ssrf

    monkeypatch.setattr(
        ssrf,
        "check_ssrf",
        lambda url: "private" if "169.254" in url else None,
    )

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            302, headers={"location": "http://169.254.169.254/latest"}
        )

    with pytest.raises(ValueError, match="Blocked"):
        pw.fetch_page("https://shop.example/item", client=_client(handler))


@pytest.fixture
def store(tmp_path):
    pages = {
        "https://shop.example/a": ['<meta property="og:price:amount" content="120">']
    }

    def fetch(url):
        return pages[url].pop(0) if len(pages[url]) > 1 else pages[url][0]

    s = pw.PriceWatchStore(tmp_path / "pw.db", page_fetcher=fetch)
    s.pages = pages
    yield s
    s.close()


def test_add_validates(store):
    with pytest.raises(ValueError):
        store.add("product", "x", {"url": "ftp://nope"})
    with pytest.raises(ValueError):
        store.add("flight", "x", {"origin": "SEA"})
    with pytest.raises(ValueError):
        store.add("car", "x", {})
    with pytest.raises(ValueError):
        store.add("product", "x", {"url": "https://shop.example/a"}, target_price=-1)


def test_product_watch_alerts_once_per_new_low(store):
    wid = store.add("product", "Headphones", {"url": "https://shop.example/a"}, 100)
    store.pages["https://shop.example/a"] = [
        '<meta property="og:price:amount" content="120">',
        '<meta property="og:price:amount" content="95">',
        '<meta property="og:price:amount" content="95">',
        '<meta property="og:price:amount" content="89">',
        '<meta property="og:price:amount" content="89">',
    ]
    alerts = [store.check(wid)[0]["alert"] for _ in range(4)]
    assert alerts == [False, True, False, True]
    watch = store.get(wid)
    assert watch["lowest_price"] == 89 and watch["last_price"] == 89
    assert [h["price"] for h in store.history(wid)] == [89, 95, 95, 120]


def test_failed_fetch_records_no_price(tmp_path):
    def boom(url):
        raise RuntimeError("timeout")

    s = pw.PriceWatchStore(tmp_path / "pw.db", page_fetcher=boom)
    wid = s.add("product", "x", {"url": "https://shop.example/b"}, 10)
    res = s.check(wid)[0]
    assert res["price"] is None and "timeout" in res["note"]
    assert s.history(wid) == []
    assert s.get(wid)["last_checked"] is not None
    s.close()


def test_flight_watch_uses_cheapest_offer(tmp_path):
    calls = []

    def search(*args):
        calls.append(args)
        return {
            "provider": "serpapi",
            "offers": [{"price": 700.0}, {"price": 640.0}],
            "api_error": "",
            "links": {},
        }

    s = pw.PriceWatchStore(tmp_path / "pw.db", flight_search=search)
    wid = s.add(
        "flight",
        "Tokyo trip",
        {"origin": "Seattle", "destination": "HND", "depart_date": "2027-01-10"},
        650,
    )
    res = s.check(wid)[0]
    assert res["price"] == 640.0 and res["alert"] is True
    assert calls[0][:3] == ("SEA", "HND", "2027-01-10")
    s.close()


def test_flight_watch_without_keys_points_to_links(tmp_path):
    s = pw.PriceWatchStore(
        tmp_path / "pw.db",
        flight_search=lambda *a: {
            "provider": "links_only",
            "offers": [],
            "api_error": "",
            "links": {"google_flights": "https://g.example"},
        },
    )
    wid = s.add(
        "flight",
        "t",
        {"origin": "SEA", "destination": "HND", "depart_date": "2027-01-10"},
    )
    assert "https://g.example" in s.check(wid)[0]["note"]
    s.close()


def test_alert_reaches_mindscope_buffer(store):
    from openjarvis.mind import events

    events.clear()
    wid = store.add("product", "Lamp", {"url": "https://shop.example/a"}, 150)
    store.check(wid)
    alerts = events.recent(kind="pricewatch")
    assert alerts and alerts[0]["name"] == "Lamp"


def test_remove_deletes_history(store):
    wid = store.add("product", "x", {"url": "https://shop.example/a"})
    store.check(wid)
    assert store.remove(wid) is True
    assert store.history(wid) == []
    assert store.remove(wid) is False


# -- Tools ------------------------------------------------------------------------


def test_tools_registered_and_work(tmp_path, monkeypatch):
    from openjarvis.tools import fork_tools

    monkeypatch.setenv("OPENJARVIS_PRICEWATCH_DB", str(tmp_path / "t.db"))
    for key in ("AMADEUS_CLIENT_ID", "SERPAPI_KEY", "DUFFEL_API_KEY"):
        monkeypatch.delenv(key, raising=False)
    pw.reset_store()
    fork_tools.ensure_registered()
    for name in ("lookup_airport", "search_flights", "pricewatch"):
        assert ToolRegistry.contains(name)

    airport = ToolRegistry.get("lookup_airport")().execute(query="Paris")
    assert "CDG" in airport.content

    flights = ToolRegistry.get("search_flights")().execute(
        origin="SEA", destination="CDG", depart_date="2027-03-01"
    )
    assert flights.success and "kayak.com" in flights.content

    tool = ToolRegistry.get("pricewatch")()
    added = tool.execute(
        action="add",
        kind="product",
        name="Kettle",
        url="https://shop.example/k",
        target_price=30,
    )
    assert added.success and "Kettle" in added.content
    listed = json.loads(tool.execute(action="list").content)
    assert listed[0]["name"] == "Kettle"
    assert not tool.execute(action="add", kind="product", url="nope").success
    assert tool.execute(action="remove", id=added.metadata["id"]).success
    assert tool.execute(action="list").content == "No watches."
    pw.reset_store()


def test_operator_manifest_loads():
    from pathlib import Path

    import tomllib

    import openjarvis.operators as ops

    path = Path(ops.__file__).parent / "data" / "pricewatch.toml"
    data = tomllib.loads(path.read_text())
    assert data["operator"]["agent"]["tools"] == ["pricewatch"]
