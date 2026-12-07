"""Pricewatch: track product pages and flight routes (ported from SageAI).

Each watch stores a target price. :meth:`PriceWatchStore.check` fetches the
current price (a product page, or the cheapest Wayfinder fare), records it in
the history, and flags an alert when it is at or below the target. The
``pricewatch`` operator runs checks on a schedule; alerts show in Mindscope.

Product pages are fetched with the SSRF guard on every redirect hop, so a
watch can never point the assistant at a private or metadata address.
"""

from __future__ import annotations

import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
from urllib.parse import urljoin, urlparse

import httpx

logger = logging.getLogger(__name__)

PRODUCT = "product"
FLIGHT = "flight"
MAX_BYTES = 2_000_000
MAX_REDIRECTS = 4
USER_AGENT = (
    "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 (KHTML, like Gecko) "
    "Chrome/124.0 Safari/537.36"
)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS watches (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    name TEXT NOT NULL,
    spec TEXT NOT NULL,
    target_price REAL,
    currency TEXT NOT NULL DEFAULT 'USD',
    last_price REAL,
    lowest_price REAL,
    last_checked REAL,
    last_alert_price REAL,
    active INTEGER NOT NULL DEFAULT 1,
    created REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    watch_id INTEGER NOT NULL REFERENCES watches(id) ON DELETE CASCADE,
    price REAL NOT NULL,
    note TEXT NOT NULL DEFAULT '',
    ts REAL NOT NULL
);
CREATE INDEX IF NOT EXISTS idx_history_watch ON history(watch_id, ts);
"""

_NUM = r"([0-9]{1,3}(?:,[0-9]{3})+(?:\.[0-9]{1,2})?|[0-9]+(?:\.[0-9]{1,2})?)"
_META_RE = re.compile(
    r"<meta[^>]+(?:property|name|itemprop)=[\"'](?:product:price:amount|"
    r"og:price:amount|price)[\"'][^>]*content=[\"']" + _NUM,
    re.IGNORECASE,
)
_META_REV_RE = re.compile(
    r"<meta[^>]+content=[\"']" + _NUM + r"[\"'][^>]*(?:property|name|itemprop)="
    r"[\"'](?:product:price:amount|og:price:amount|price)[\"']",
    re.IGNORECASE,
)
_JSONLD_RE = re.compile(r"\"(?:price|lowPrice)\"\s*:\s*\"?" + _NUM + r"\"?")
_CURRENCY_RE = re.compile(r"(?:\$|US\$|€|£|₹)\s?" + _NUM)


def _num(text: str) -> Optional[float]:
    try:
        value = float(text.replace(",", ""))
    except ValueError:
        return None
    return value if value > 0 else None


def extract_price(html: str) -> Optional[float]:
    """Find a product price in a page: meta tags, then JSON-LD, then text."""
    if not html:
        return None
    for pattern in (_META_RE, _META_REV_RE, _JSONLD_RE, _CURRENCY_RE):
        match = pattern.search(html)
        if match:
            value = _num(match.group(1))
            if value is not None:
                return value
    return None


def fetch_page(url: str, client: Optional[httpx.Client] = None) -> str:
    """GET a public web page, checking every redirect hop for SSRF."""
    from openjarvis.security.ssrf import check_ssrf

    own = client is None
    http = client or httpx.Client(timeout=10.0, follow_redirects=False)
    try:
        current = url
        for _ in range(MAX_REDIRECTS + 1):
            if urlparse(current).scheme not in ("http", "https"):
                raise ValueError(f"Only http(s) URLs can be watched: {current}")
            problem = check_ssrf(current)
            if problem:
                raise ValueError(f"Blocked URL: {problem}")
            resp = http.get(
                current, headers={"User-Agent": USER_AGENT}, follow_redirects=False
            )
            if resp.is_redirect and resp.headers.get("location"):
                current = urljoin(current, resp.headers["location"])
                continue
            resp.raise_for_status()
            return resp.text[:MAX_BYTES]
        raise ValueError("Too many redirects")
    finally:
        if own:
            http.close()


def default_db_path() -> Path:
    override = os.environ.get("OPENJARVIS_PRICEWATCH_DB")
    if override:
        return Path(override).expanduser()
    from openjarvis.core.paths import get_config_dir

    return get_config_dir() / "pricewatch.db"


class PriceWatchStore:
    """SQLite-backed price watches and their history."""

    def __init__(
        self,
        db_path: str | Path | None = None,
        *,
        page_fetcher: Callable[[str], str] = fetch_page,
        flight_search: Optional[Callable[..., Dict[str, Any]]] = None,
    ) -> None:
        self.db_path = Path(db_path) if db_path else default_db_path()
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._conn.execute("PRAGMA foreign_keys = ON")
        self._conn.executescript(_SCHEMA)
        self._conn.commit()
        self._fetch_page = page_fetcher
        self._flight_search = flight_search

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    # -- CRUD ---------------------------------------------------------------

    def add(
        self,
        kind: str,
        name: str,
        spec: Dict[str, Any],
        target_price: Optional[float] = None,
        currency: str = "USD",
    ) -> int:
        kind = (kind or "").strip().lower()
        if kind == PRODUCT:
            url = str(spec.get("url", "")).strip()
            if urlparse(url).scheme not in ("http", "https"):
                raise ValueError("A product watch needs an http(s) url")
            spec = {"url": url}
        elif kind == FLIGHT:
            from openjarvis.travel.wayfinder import resolve_iata

            origin = resolve_iata(str(spec.get("origin", "")))
            dest = resolve_iata(str(spec.get("destination", "")))
            if not origin or not dest or not spec.get("depart_date"):
                raise ValueError(
                    "A flight watch needs origin, destination and depart_date"
                )
            spec = {
                "origin": origin,
                "destination": dest,
                "depart_date": str(spec["depart_date"]),
                "return_date": str(spec.get("return_date") or ""),
                "passengers": int(spec.get("passengers") or 1),
                "cabin": str(spec.get("cabin") or "ECONOMY"),
            }
        else:
            raise ValueError("kind must be 'product' or 'flight'")
        if target_price is not None:
            target_price = float(target_price)
            if target_price <= 0:
                raise ValueError("target_price must be positive")
        with self._lock:
            cur = self._conn.execute(
                "INSERT INTO watches (kind, name, spec, target_price, currency,"
                " created) VALUES (?, ?, ?, ?, ?, ?)",
                (
                    kind,
                    (name or "").strip() or f"{kind} watch",
                    json.dumps(spec),
                    target_price,
                    (currency or "USD").upper()[:3],
                    time.time(),
                ),
            )
            self._conn.commit()
            return int(cur.lastrowid)

    def get(self, watch_id: int) -> Optional[Dict[str, Any]]:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM watches WHERE id = ?", (int(watch_id),)
            ).fetchone()
        return self._row(row) if row else None

    def list(self, include_inactive: bool = False) -> List[Dict[str, Any]]:
        sql = "SELECT * FROM watches"
        if not include_inactive:
            sql += " WHERE active = 1"
        with self._lock:
            rows = self._conn.execute(sql + " ORDER BY id").fetchall()
        return [self._row(r) for r in rows]

    def remove(self, watch_id: int) -> bool:
        with self._lock:
            cur = self._conn.execute(
                "DELETE FROM watches WHERE id = ?", (int(watch_id),)
            )
            self._conn.commit()
            return cur.rowcount > 0

    def history(self, watch_id: int, limit: int = 30) -> List[Dict[str, Any]]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT price, note, ts FROM history WHERE watch_id = ?"
                " ORDER BY ts DESC, id DESC LIMIT ?",
                (int(watch_id), int(limit)),
            ).fetchall()
        return [dict(r) for r in rows]

    @staticmethod
    def _row(row: sqlite3.Row) -> Dict[str, Any]:
        data = dict(row)
        data["spec"] = json.loads(data["spec"])
        data["active"] = bool(data["active"])
        return data

    # -- checking -------------------------------------------------------------

    def _observe(self, watch: Dict[str, Any]) -> tuple[Optional[float], str]:
        spec = watch["spec"]
        if watch["kind"] == PRODUCT:
            try:
                price = extract_price(self._fetch_page(spec["url"]))
            except Exception as exc:
                return None, f"fetch failed: {exc}"
            if price is None:
                return None, "no price found on the page"
            return price, "page"
        search = self._flight_search
        if search is None:
            from openjarvis.travel.wayfinder import search_flights as search
        try:
            res = search(
                spec["origin"],
                spec["destination"],
                spec["depart_date"],
                spec.get("return_date", ""),
                spec.get("passengers", 1),
                spec.get("cabin", "ECONOMY"),
            )
        except Exception as exc:
            return None, f"search failed: {exc}"
        if res.get("offers"):
            return min(o["price"] for o in res["offers"]), f"via {res['provider']}"
        if res.get("api_error"):
            return None, res["api_error"]
        return None, ("no fare API key set; check " + res["links"]["google_flights"])

    def check(self, watch_id: Optional[int] = None) -> List[Dict[str, Any]]:
        """Check one or all active watches; returns one result per watch."""
        watches = self.list()
        if watch_id is not None:
            watches = [w for w in watches if w["id"] == int(watch_id)]
        results = []
        for watch in watches:
            price, note = self._observe(watch)
            alert = False
            dropped = False
            now = time.time()
            with self._lock:
                if price is not None:
                    prev_low = watch["lowest_price"]
                    dropped = watch["last_price"] is not None and (
                        price < watch["last_price"]
                    )
                    low = price if prev_low is None else min(prev_low, price)
                    target = watch["target_price"]
                    last_alert = watch["last_alert_price"]
                    # Alert once per new low at or under the target.
                    alert = (
                        target is not None
                        and price <= target
                        and (last_alert is None or price < last_alert)
                    )
                    self._conn.execute(
                        "UPDATE watches SET last_price = ?, lowest_price = ?,"
                        " last_checked = ?, last_alert_price = ? WHERE id = ?",
                        (
                            price,
                            low,
                            now,
                            price if alert else last_alert,
                            watch["id"],
                        ),
                    )
                    self._conn.execute(
                        "INSERT INTO history (watch_id, price, note, ts)"
                        " VALUES (?, ?, ?, ?)",
                        (watch["id"], price, note[:200], now),
                    )
                else:
                    self._conn.execute(
                        "UPDATE watches SET last_checked = ? WHERE id = ?",
                        (now, watch["id"]),
                    )
                self._conn.commit()
            result = {
                "id": watch["id"],
                "name": watch["name"],
                "kind": watch["kind"],
                "price": price,
                "previous_price": watch["last_price"],
                "target_price": watch["target_price"],
                "currency": watch["currency"],
                "dropped": dropped,
                "alert": alert,
                "note": note,
            }
            if alert:
                _publish_alert(result)
            results.append(result)
        return results


def _publish_alert(result: Dict[str, Any]) -> None:
    try:
        from openjarvis.mind.events import publish

        data = {k: v for k, v in result.items() if k != "kind"}
        data["watch_kind"] = result["kind"]
        publish(None, "pricewatch", {"action": "alert", **data})
    except Exception:  # pragma: no cover - Mindscope is optional
        logger.debug("Pricewatch alert not published", exc_info=True)


_store: Optional[PriceWatchStore] = None
_store_lock = threading.Lock()


def get_store() -> PriceWatchStore:
    global _store
    with _store_lock:
        if _store is None or _store.db_path != default_db_path():
            _store = PriceWatchStore()
        return _store


def reset_store() -> None:
    global _store
    with _store_lock:
        if _store is not None:
            _store.close()
        _store = None


__all__ = [
    "FLIGHT",
    "PRODUCT",
    "PriceWatchStore",
    "extract_price",
    "fetch_page",
    "get_store",
    "reset_store",
]
