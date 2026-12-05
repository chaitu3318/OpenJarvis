"""Fork-only travel and shopping helpers (see FORK_CHANGES.md).

* :mod:`.wayfinder` resolves airports and searches flights: free booking
  deep links always, live fares when an Amadeus, SerpApi or Duffel key is set.
* :mod:`.pricewatch` tracks product pages and flight routes, records price
  history, and flags drops to a target price.
"""
