"""
tests.test_intel_offline — external intel with mocked sources (no network),
plus the synthetic regime detector on simulated tick streams.

Run:  python -m tests.test_intel_offline        (add --live to also hit real sources)
"""
from __future__ import annotations

import asyncio
import json
import sys
import time

import httpx
import numpy as np

from intel.external_intel import (ExternalIntel, headline_sentiment, parse_calendar,
                                  parse_feed, regime_for_series)

NOW = time.time()
RSS = f"""<?xml version="1.0"?><rss version="2.0"><channel>
<item><title>Stocks rally to record high as inflation cools</title><link>https://x/1</link>
<pubDate>{time.strftime('%a, %d %b %Y %H:%M:%S +0000', time.gmtime(NOW - 600))}</pubDate></item>
<item><title>Regional bank collapse sparks contagion fears</title><link>https://x/2</link>
<pubDate>{time.strftime('%a, %d %b %Y %H:%M:%S +0000', time.gmtime(NOW - 1200))}</pubDate></item>
<item><title>Stocks rally to record high as inflation cools</title><link>https://x/dup</link></item>
</channel></rss>"""
ATOM = """<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">
<entry><title>Bitcoin plunges after exchange hacked</title><link href="https://y/1"/>
<updated>2099-01-01T00:00:00Z</updated></entry></feed>"""
CAL = [{"title": "Non-Farm Payrolls", "country": "USD", "impact": "High",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(NOW + 15 * 60)),
        "forecast": "180K", "previous": "150K"},
       {"title": "Minor PMI", "country": "NZD", "impact": "Low",
        "date": time.strftime("%Y-%m-%dT%H:%M:%S+00:00", time.gmtime(NOW + 3600))}]
FNG = {"data": [{"value": "10", "value_classification": "Extreme Fear"}, {"value": "14"}]}


def yahoo(last, prev):
    ts = [int(NOW) - 3600 * (40 - i) for i in range(40)]
    closes = [prev] * 39 + [last]
    return {"chart": {"result": [{"timestamp": ts, "indicators": {"quote": [{"close": closes}]}}]}}


def handler(req: httpx.Request) -> httpx.Response:
    u = str(req.url)
    if "dowjones" in u and "topstories" in u:
        return httpx.Response(200, text=RSS)
    if "coindesk" in u:
        return httpx.Response(200, text=ATOM)
    if "faireconomy" in u:
        return httpx.Response(200, json=CAL)
    if "alternative.me" in u:
        return httpx.Response(200, json=FNG)
    if "%5EVIX" in u:
        return httpx.Response(200, json=yahoo(31.0, 20.0))
    if "DX-Y.NYB" in u:
        return httpx.Response(200, json=yahoo(105.0, 103.9))
    if "query1.finance.yahoo.com" in u:
        return httpx.Response(200, json=yahoo(100.0, 100.0))
    return httpx.Response(403, text="blocked")              # other feeds "fail"


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


async def _run(live: bool):
    print("== parsers & sentiment ==")
    check("positive headline scores > 0", headline_sentiment("Stocks rally to record high")["score"] > 0)
    s = headline_sentiment("Regional bank collapse sparks contagion fears")
    check("crisis headline negative + shock", s["score"] < 0 and s["shock"], str(s))
    check("RSS parsed", len(parse_feed(RSS, "t", "macro")) == 3)
    check("Atom parsed", parse_feed(ATOM, "t", "crypto")[0]["title"].startswith("Bitcoin"))
    check("garbage XML doesn't crash", parse_feed("<not xml", "t", "macro") == [])
    cal = parse_calendar(CAL, NOW)
    check("high-impact release in 15 min → event-risk window", cal["event_risk_window"]
          and cal["next_high_impact"]["title"] == "Non-Farm Payrolls")
    check("low-impact events ignored", all(e["impact"] != "low" for e in cal["upcoming"]))

    print("\n== snapshot with failing sources isolated ==")
    intel = ExternalIntel(http=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    snap = await intel.snapshot()
    n = snap["news"]
    check("headlines merged & de-duplicated", n["count"] == 3, str([h["title"] for h in n["headlines"]]))
    check("dead feeds reported, not fatal", len(n["errors"]) == 5 and n["sources_ok"] == 2)
    check("shock headlines surfaced", len(n["shock_headlines"]) == 2)
    check("VIX parsed", snap["cross_assets"]["VIX"]["last"] == 31.0)
    check("DXY 24h move computed", snap["cross_assets"]["DXY"]["chg_24h_pct"] == round((105 / 103.9 - 1) * 100, 3))
    check("Fear & Greed parsed", snap["fear_greed"]["value"] == 10 and snap["fear_greed"]["change_1d"] == -4)
    mr = snap["macro_risk"]
    check("macro risk HIGH with reasons", mr["level"] == "high" and len(mr["reasons"]) >= 4, json.dumps(mr))
    t0 = time.perf_counter(); await intel.snapshot(); dt = time.perf_counter() - t0
    check("second snapshot served from cache", dt < 0.5, f"{dt*1000:.0f} ms")
    await intel.aclose()

    print("\n== synthetic regime detector ==")
    rng = np.random.default_rng(5)
    times = np.arange(600) * 2.0
    calm = 1000 * np.exp(np.cumsum(rng.normal(0, 0.0004, 600)))
    reg = regime_for_series("R_75", calm, times)
    check("steady stream → normal/calm", reg["regime"] in ("normal", "calm"), reg["regime"])
    check("realized σ in the right ballpark of design 0.75",
          0.3 < reg["vs_design"] < 3, f"realized {reg['sigma_realized']} vs design 0.75")
    rets = rng.normal(0, 0.0004, 600); rets[-20] = 0.02
    spike = 1000 * np.exp(np.cumsum(rets))
    check("recent jump → spike", regime_for_series("BOOM1000", spike, times)["regime"] == "spike")
    rets = np.concatenate([rng.normal(0, 0.0003, 550), rng.normal(0, 0.0007, 50)])
    check("vol expansion detected", regime_for_series("R_50", 1000 * np.exp(np.cumsum(rets)), times)["regime"]
          in ("expanding", "spike"))
    slow = np.concatenate([np.arange(550) * 2.0, 1100 + np.arange(50) * 4.0])
    check("tick-arrival slowdown measured", regime_for_series("R_75", calm, slow)["tick_speed_change"] > 1.5)

    if live:
        print("\n== LIVE sources ==")
        intel = ExternalIntel()
        snap = await intel.snapshot()
        n = snap["news"]
        print(f"  news: {n['count']} headlines from {n['sources_ok']}/{len(intel.feeds)} feeds, "
              f"sentiment {n['sentiment_avg']}, errors {list(n['errors'])}")
        for h in n["headlines"][:3]:
            print(f"    · [{h['source']}] {h['title'][:90]}  ({h['sentiment']['score']:+.2f})")
        print("  fear&greed:", snap["fear_greed"])
        print("  cross assets:", {k: v.get('last') for k, v in snap["cross_assets"].items()})
        print("  next high-impact:", (snap["calendar"].get("next_high_impact") or {}).get("title"))
        print("  macro risk:", snap["macro_risk"])
        check("live: most news feeds reachable", n["sources_ok"] >= 4)
        check("live: cross-asset prices", all("last" in v for v in snap["cross_assets"].values()))
        await intel.aclose()
    print("\n✅ EXTERNAL INTEL TEST PASSED")


def test_intel_offline():
    asyncio.run(_run(False))


if __name__ == "__main__":
    asyncio.run(_run("--live" in sys.argv))
