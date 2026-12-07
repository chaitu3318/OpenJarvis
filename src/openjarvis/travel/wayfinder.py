"""Wayfinder: airport lookup and flight search (ported from SageAI's travel plugin).

Works with no keys at all: every search returns pre-filled Google Flights,
Kayak and Skyscanner links. Live fares come from the first configured
provider, checked in this order:

* Amadeus: ``AMADEUS_CLIENT_ID`` + ``AMADEUS_CLIENT_SECRET``
  (``AMADEUS_HOST`` defaults to the free test API)
* SerpApi Google Flights: ``SERPAPI_KEY``
* Duffel: ``DUFFEL_API_KEY``

Keys are read from the environment, which ``credentials.toml`` populates.
"""

from __future__ import annotations

import logging
import os
import urllib.parse
from datetime import date, datetime, timedelta
from typing import Any, Callable, Dict, List, Optional

import httpx

logger = logging.getLogger(__name__)

LINKS_ONLY = "links_only"
AMADEUS = "amadeus"
SERPAPI = "serpapi"
DUFFEL = "duffel"
CABINS = ("ECONOMY", "PREMIUM_ECONOMY", "BUSINESS", "FIRST")
MAX_OFFERS = 6
TIMEOUT = 15.0

# A small built-in index of major hubs. Any other 3-letter IATA code still works.
AIRPORTS: dict[str, dict[str, str]] = {
    "SEA": {"city": "Seattle", "name": "Seattle-Tacoma Intl", "country": "US"},
    "PDX": {"city": "Portland", "name": "Portland Intl", "country": "US"},
    "SFO": {"city": "San Francisco", "name": "San Francisco Intl", "country": "US"},
    "SJC": {"city": "San Jose", "name": "San Jose Mineta Intl", "country": "US"},
    "LAX": {"city": "Los Angeles", "name": "Los Angeles Intl", "country": "US"},
    "SAN": {"city": "San Diego", "name": "San Diego Intl", "country": "US"},
    "LAS": {"city": "Las Vegas", "name": "Harry Reid Intl", "country": "US"},
    "PHX": {"city": "Phoenix", "name": "Phoenix Sky Harbor Intl", "country": "US"},
    "DEN": {"city": "Denver", "name": "Denver Intl", "country": "US"},
    "ORD": {"city": "Chicago", "name": "O'Hare Intl", "country": "US"},
    "DFW": {"city": "Dallas", "name": "Dallas Fort Worth Intl", "country": "US"},
    "AUS": {"city": "Austin", "name": "Austin-Bergstrom Intl", "country": "US"},
    "IAH": {"city": "Houston", "name": "George Bush Intercontinental", "country": "US"},
    "ATL": {
        "city": "Atlanta",
        "name": "Hartsfield-Jackson Atlanta Intl",
        "country": "US",
    },
    "MIA": {"city": "Miami", "name": "Miami Intl", "country": "US"},
    "MCO": {"city": "Orlando", "name": "Orlando Intl", "country": "US"},
    "JFK": {"city": "New York", "name": "John F. Kennedy Intl", "country": "US"},
    "EWR": {"city": "Newark", "name": "Newark Liberty Intl", "country": "US"},
    "LGA": {"city": "New York", "name": "LaGuardia", "country": "US"},
    "BOS": {"city": "Boston", "name": "Boston Logan Intl", "country": "US"},
    "IAD": {"city": "Washington DC", "name": "Dulles Intl", "country": "US"},
    "DCA": {"city": "Washington DC", "name": "Reagan National", "country": "US"},
    "HNL": {"city": "Honolulu", "name": "Daniel K. Inouye Intl", "country": "US"},
    "YYZ": {"city": "Toronto", "name": "Toronto Pearson Intl", "country": "CA"},
    "YVR": {"city": "Vancouver", "name": "Vancouver Intl", "country": "CA"},
    "MEX": {"city": "Mexico City", "name": "Benito Juarez Intl", "country": "MX"},
    "LHR": {"city": "London", "name": "London Heathrow", "country": "UK"},
    "LGW": {"city": "London", "name": "London Gatwick", "country": "UK"},
    "CDG": {"city": "Paris", "name": "Charles de Gaulle", "country": "FR"},
    "AMS": {"city": "Amsterdam", "name": "Amsterdam Schiphol", "country": "NL"},
    "FRA": {"city": "Frankfurt", "name": "Frankfurt Airport", "country": "DE"},
    "MUC": {"city": "Munich", "name": "Munich Airport", "country": "DE"},
    "ZRH": {"city": "Zurich", "name": "Zurich Airport", "country": "CH"},
    "MAD": {"city": "Madrid", "name": "Adolfo Suarez Madrid-Barajas", "country": "ES"},
    "FCO": {"city": "Rome", "name": "Leonardo da Vinci-Fiumicino", "country": "IT"},
    "IST": {"city": "Istanbul", "name": "Istanbul Airport", "country": "TR"},
    "DXB": {"city": "Dubai", "name": "Dubai Intl", "country": "AE"},
    "DOH": {"city": "Doha", "name": "Hamad Intl", "country": "QA"},
    "AUH": {"city": "Abu Dhabi", "name": "Zayed Intl", "country": "AE"},
    "DEL": {"city": "Delhi", "name": "Indira Gandhi Intl", "country": "IN"},
    "BOM": {
        "city": "Mumbai",
        "name": "Chhatrapati Shivaji Maharaj Intl",
        "country": "IN",
    },
    "BLR": {"city": "Bengaluru", "name": "Kempegowda Intl", "country": "IN"},
    "HYD": {"city": "Hyderabad", "name": "Rajiv Gandhi Intl", "country": "IN"},
    "MAA": {"city": "Chennai", "name": "Chennai Intl", "country": "IN"},
    "SIN": {"city": "Singapore", "name": "Singapore Changi", "country": "SG"},
    "BKK": {"city": "Bangkok", "name": "Suvarnabhumi", "country": "TH"},
    "KUL": {"city": "Kuala Lumpur", "name": "Kuala Lumpur Intl", "country": "MY"},
    "HKG": {"city": "Hong Kong", "name": "Hong Kong Intl", "country": "HK"},
    "TPE": {"city": "Taipei", "name": "Taiwan Taoyuan Intl", "country": "TW"},
    "ICN": {"city": "Seoul", "name": "Incheon Intl", "country": "KR"},
    "HND": {"city": "Tokyo", "name": "Tokyo Haneda", "country": "JP"},
    "NRT": {"city": "Tokyo", "name": "Narita Intl", "country": "JP"},
    "SYD": {"city": "Sydney", "name": "Sydney Kingsford Smith", "country": "AU"},
    "MEL": {"city": "Melbourne", "name": "Melbourne Airport", "country": "AU"},
    "AKL": {"city": "Auckland", "name": "Auckland Airport", "country": "NZ"},
}


def lookup_airports(
    query: str, limit: int = 8, *, by_country: bool = True
) -> List[Dict[str, str]]:
    """Airports whose code, city, name or (optionally) country matches *query*."""
    q = (query or "").strip().lower()
    if not q:
        return []
    exact = [c for c in AIRPORTS if c.lower() == q]
    rest = [
        c
        for c, info in AIRPORTS.items()
        if c not in exact
        and (
            (len(q) >= 3 and (q in info["city"].lower() or q in info["name"].lower()))
            or (by_country and q == info["country"].lower())
        )
    ]
    return [{"code": c, **AIRPORTS[c]} for c in (exact + rest)[:limit]]


def resolve_iata(query: str) -> str:
    """Best-effort IATA code for a city, airport name or code."""
    q = (query or "").strip()
    if not q:
        return ""
    if len(q) == 3 and q.isalpha() and (q.upper() in AIRPORTS or q.isupper()):
        return q.upper()
    matches = lookup_airports(q, limit=1, by_country=False)
    if matches:
        return matches[0]["code"]
    return q.upper() if len(q) == 3 and q.isalpha() else q


def _check_date(value: str, field: str) -> str:
    value = (value or "").strip()
    if not value:
        return ""
    try:
        datetime.strptime(value, "%Y-%m-%d")
    except ValueError as exc:
        raise ValueError(f"{field} must be YYYY-MM-DD, got {value!r}") from exc
    return value


def booking_links(
    origin: str, destination: str, depart_date: str, return_date: str = ""
) -> Dict[str, str]:
    """Pre-filled search links that need no API key."""
    o, d = resolve_iata(origin), resolve_iata(destination)
    query = f"Flights from {o} to {d} on {depart_date}"
    if return_date:
        query += f" returning {return_date}"
    kayak = f"{o}-{d}/{depart_date}" + (f"/{return_date}" if return_date else "")
    sky_out = depart_date.replace("-", "")[2:]
    sky_ret = f"/{return_date.replace('-', '')[2:]}" if return_date else ""
    return {
        "google_flights": "https://www.google.com/travel/flights?q="
        + urllib.parse.quote(query),
        "kayak": f"https://www.kayak.com/flights/{kayak}?sort=bestflight_a",
        "skyscanner": "https://www.skyscanner.com/transport/flights/"
        f"{o.lower()}/{d.lower()}/{sky_out}{sky_ret}/",
    }


def active_provider(env: Optional[Dict[str, str]] = None) -> str:
    env = os.environ if env is None else env
    if env.get("AMADEUS_CLIENT_ID") and env.get("AMADEUS_CLIENT_SECRET"):
        return AMADEUS
    if env.get("SERPAPI_KEY"):
        return SERPAPI
    if env.get("DUFFEL_API_KEY"):
        return DUFFEL
    return LINKS_ONLY


def _offer(provider, price, currency, carrier, stops, duration, depart_at):
    return {
        "provider": provider,
        "price": float(price or 0),
        "currency": currency or "USD",
        "carrier": carrier or "",
        "stops": max(0, int(stops)),
        "duration": duration or "",
        "depart_at": depart_at or "",
    }


def _search_amadeus(client, env, o, d, dep, ret, passengers, cabin, max_price):
    host = (env.get("AMADEUS_HOST") or "https://test.api.amadeus.com").rstrip("/")
    tok = client.post(
        f"{host}/v1/security/oauth2/token",
        data={
            "grant_type": "client_credentials",
            "client_id": env["AMADEUS_CLIENT_ID"],
            "client_secret": env["AMADEUS_CLIENT_SECRET"],
        },
    )
    tok.raise_for_status()
    params: Dict[str, Any] = {
        "originLocationCode": o,
        "destinationLocationCode": d,
        "departureDate": dep,
        "adults": passengers,
        "travelClass": cabin,
        "currencyCode": "USD",
        "max": MAX_OFFERS,
    }
    if ret:
        params["returnDate"] = ret
    if max_price is not None:
        params["maxPrice"] = int(max_price)
    r = client.get(
        f"{host}/v2/shopping/flight-offers",
        headers={"Authorization": f"Bearer {tok.json()['access_token']}"},
        params=params,
    )
    r.raise_for_status()
    offers = []
    for item in r.json().get("data") or []:
        price = item.get("price") or {}
        itins = item.get("itineraries") or []
        segs = itins[0].get("segments", []) if itins else []
        offers.append(
            _offer(
                AMADEUS,
                price.get("total"),
                price.get("currency"),
                segs[0].get("carrierCode") if segs else "",
                len(segs) - 1,
                itins[0].get("duration") if itins else "",
                (segs[0].get("departure") or {}).get("at") if segs else "",
            )
        )
    return offers


def _search_serpapi(client, env, o, d, dep, ret, passengers, cabin, max_price):
    params = {
        "engine": "google_flights",
        "departure_id": o,
        "arrival_id": d,
        "outbound_date": dep,
        "currency": "USD",
        "type": "1" if ret else "2",
        "adults": passengers,
        "travel_class": CABINS.index(cabin) + 1,
        "api_key": env["SERPAPI_KEY"],
    }
    if ret:
        params["return_date"] = ret
    if max_price is not None:
        params["max_price"] = int(max_price)
    r = client.get("https://serpapi.com/search.json", params=params)
    r.raise_for_status()
    data = r.json()
    offers = []
    for grp in (data.get("best_flights") or []) + (data.get("other_flights") or []):
        flights = grp.get("flights") or []
        offers.append(
            _offer(
                SERPAPI,
                grp.get("price"),
                "USD",
                flights[0].get("airline") if flights else "",
                len(flights) - 1,
                f"{grp.get('total_duration', '?')} min",
                (flights[0].get("departure_airport") or {}).get("time")
                if flights
                else "",
            )
        )
    return offers[:MAX_OFFERS]


def _search_duffel(client, env, o, d, dep, ret, passengers, cabin, max_price):
    slices = [{"origin": o, "destination": d, "departure_date": dep}]
    if ret:
        slices.append({"origin": d, "destination": o, "departure_date": ret})
    r = client.post(
        "https://api.duffel.com/air/offer_requests?return_offers=true",
        headers={
            "Authorization": f"Bearer {env['DUFFEL_API_KEY']}",
            "Duffel-Version": "v2",
            "Content-Type": "application/json",
        },
        json={
            "data": {
                "slices": slices,
                "passengers": [{"type": "adult"} for _ in range(passengers)],
                "cabin_class": cabin.lower(),
            }
        },
    )
    r.raise_for_status()
    raw = (r.json().get("data") or {}).get("offers") or []
    raw.sort(key=lambda off: float(off.get("total_amount") or 0))
    offers = []
    for off in raw:
        if max_price is not None and float(off.get("total_amount") or 0) > max_price:
            continue
        sl = off.get("slices") or []
        segs = sl[0].get("segments", []) if sl else []
        offers.append(
            _offer(
                DUFFEL,
                off.get("total_amount"),
                off.get("total_currency"),
                (off.get("owner") or {}).get("name"),
                len(segs) - 1,
                sl[0].get("duration") if sl else "",
                segs[0].get("departing_at") if segs else "",
            )
        )
    return offers[:MAX_OFFERS]


_PROVIDERS: Dict[str, Callable[..., List[Dict[str, Any]]]] = {
    AMADEUS: _search_amadeus,
    SERPAPI: _search_serpapi,
    DUFFEL: _search_duffel,
}


def search_flights(
    origin: str,
    destination: str,
    depart_date: str = "",
    return_date: str = "",
    passengers: int = 1,
    cabin: str = "ECONOMY",
    max_price: Optional[float] = None,
    *,
    env: Optional[Dict[str, str]] = None,
    client: Optional[httpx.Client] = None,
) -> Dict[str, Any]:
    """Search one route. Always returns booking links; live offers when keyed.

    Provider errors never raise: they land in ``api_error`` so the links
    still reach the user.
    """
    env = dict(os.environ) if env is None else env
    o, d = resolve_iata(origin), resolve_iata(destination)
    if not o or not d:
        raise ValueError("origin and destination are required")
    dep = (
        _check_date(depart_date, "depart_date")
        or (date.today() + timedelta(days=30)).isoformat()
    )
    ret = _check_date(return_date, "return_date")
    if ret and ret < dep:
        raise ValueError("return_date is before depart_date")
    cabin = (cabin or "ECONOMY").strip().upper().replace(" ", "_")
    if cabin not in CABINS:
        cabin = "ECONOMY"
    passengers = max(1, min(9, int(passengers or 1)))
    if max_price is not None:
        max_price = float(max_price)

    provider = active_provider(env)
    offers: List[Dict[str, Any]] = []
    api_error = ""
    if provider != LINKS_ONLY:
        own = client is None
        http = client or httpx.Client(timeout=TIMEOUT)
        try:
            offers = _PROVIDERS[provider](
                http, env, o, d, dep, ret, passengers, cabin, max_price
            )
            offers.sort(key=lambda x: x["price"])
        except Exception as exc:  # network, auth, schema drift
            logger.info("Wayfinder %s search failed: %s", provider, exc)
            api_error = f"{provider}: {exc}"
        finally:
            if own:
                http.close()
    return {
        "origin": o,
        "destination": d,
        "depart_date": dep,
        "return_date": ret,
        "passengers": passengers,
        "cabin": cabin,
        "provider": provider,
        "offers": offers,
        "links": booking_links(o, d, dep, ret),
        "api_error": api_error,
    }


def format_search(res: Dict[str, Any]) -> str:
    trip = f" returning {res['return_date']}" if res["return_date"] else " one-way"
    lines = [
        f"Flights {res['origin']} -> {res['destination']} on {res['depart_date']}"
        f"{trip} ({res['passengers']} adult, {res['cabin'].lower()})."
    ]
    if res["offers"]:
        lines.append(f"Live fares via {res['provider']}:")
        for i, off in enumerate(res["offers"], 1):
            lines.append(
                f"  {i}. {off['carrier']} {off['currency']} {off['price']:.2f},"
                f" {off['stops']} stop(s), {off['duration']}, departs"
                f" {off['depart_at']}"
            )
    elif res["api_error"]:
        lines.append(f"Live fares unavailable ({res['api_error']}).")
    else:
        lines.append(
            "No fare API key is set (AMADEUS_CLIENT_ID/SECRET, SERPAPI_KEY or"
            " DUFFEL_API_KEY), so here are pre-filled searches:"
        )
    links = res["links"]
    lines += [
        f"  Google Flights: {links['google_flights']}",
        f"  Kayak: {links['kayak']}",
        f"  Skyscanner: {links['skyscanner']}",
    ]
    return "\n".join(lines)


__all__ = [
    "AIRPORTS",
    "active_provider",
    "booking_links",
    "format_search",
    "lookup_airports",
    "resolve_iata",
    "search_flights",
]
