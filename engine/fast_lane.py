"""
engine.fast_lane
────────────────
Millisecond execution. No AI in the hot path.

The all-market sweep ranks every priced contract on every market. The fast
lane takes the most promising ones (closest to profitable, allowed by YOUR
contract selection) and streams their live prices from Deriv — one standing
subscription each, so it doesn't spend the quote rate limit. On EVERY price
update it re-computes

        EV = p_eff × payout − 1          (p_eff: model + our real record)

and the instant it clears the bar it runs the guardrails and fires:

    your contract selection · pricing model must fit the index (or our trades
    prove it) · daily loss limit · max open positions · one position per
    market+contract · per-signal cooldown · Kelly stake within your risk caps

Every check is published to the live feed, every order with its latency.
The 40-agent War Room keeps debating in the background; the fast lane never
waits for an AI reply.
"""
from __future__ import annotations

import asyncio
import math
import time
from typing import Any, Dict, List, Optional, Tuple

from config import TradingMode, settings
from core.contracts import ContractError, build_proposal, is_allowed
from utils.logger import get_logger

from agents.schemas import MarketContext
from engine.consensus import ConsensusResult
from engine.events import bus

log = get_logger(__name__)

WATCH_MAX = 24               # live price streams held open at once
COOLDOWN_S = 90.0            # per market+contract after a fire
PULSE_S = 3.0                # how often the feed gets a heartbeat summary
POLL_GAP_S = 1.5             # fallback polling pace if streams are refused


def fmt_params(p: Dict[str, Any]) -> str:
    unit = {"t": "tick", "s": "sec", "m": "min", "h": "hour", "d": "day"}
    out = []
    if p.get("duration") is not None:
        u = unit.get(str(p.get("duration_unit", "t")), p.get("duration_unit"))
        out.append(f"{p['duration']} {u}{'s' if str(p['duration']) != '1' else ''}")
    if p.get("barrier") is not None:
        out.append(f"barrier {p['barrier']}")
    if p.get("barrier2") is not None:
        out.append(f"low {p['barrier2']}")
    if p.get("selected_tick") is not None:
        out.append(f"tick #{p['selected_tick']}")
    return ", ".join(out)


class FastLane:
    def __init__(self, loop) -> None:
        self.loop = loop                      # TradingLoop (deriv, execution, war_room…)
        self.watch: Dict[Tuple[str, str], Dict[str, Any]] = {}
        self._tasks: Dict[Tuple[str, str], asyncio.Task] = {}
        self._cooldown: Dict[Tuple[str, str], float] = {}
        self._firing: set = set()
        self._gate_said: Dict[Tuple[str, str], Tuple[str, float, int]] = {}   # de-spam
        self._backoff: Dict[Tuple[str, str], int] = {}      # consecutive stream failures
        self._explore_times: List[float] = []
        self._explore_next = 0.0
        self._refusals = 0
        self._refusal_said = 0.0
        self.stream_ok = True                 # False → poll instead of subscribing
        self.stats = {"checks": 0, "updates": 0, "signals": 0, "fires": 0, "blocked": 0,
                      "last_fire_ms": None, "avg_fire_ms": None, "started": time.time(),
                      "checks_window": []}
        self._fire_ms: List[float] = []
        self._stop = asyncio.Event()

    # ── watchlist from the sweep ─────────────────────────────────────────────
    def update_watchlist(self, boards: Dict[str, List[Dict[str, Any]]]) -> None:
        """boards: symbol → every evaluated candidate on that market."""
        pool = []
        for sym, rows in boards.items():
            for c in rows:
                if not (is_allowed(c["contract"]) and c.get("payout_ratio")):
                    continue
                # Don't spend stream slots on setups that can never trade: an index
                # where the maths doesn't fit, unless our own trades have proven it.
                proven_by_trades = c.get("evidence_n", 0) >= 20 and c.get("evidence_z", 0) >= 1.645
                if c.get("model_ok") is False and not proven_by_trades:
                    continue
                pool.append({**c, "symbol": sym})
        pool.sort(key=lambda c: c["ev_eff"], reverse=True)
        want = {(c["symbol"], c["key"]): c for c in pool[:WATCH_MAX]}
        for k in list(self.watch):
            if k not in want:
                self._drop(k)
        for k, c in want.items():
            if k in self.watch:
                self.watch[k].update({x: c.get(x) for x in ("p_eff", "p_model", "ev_eff", "proven", "model_ok",
                                                         "mispriced", "evidence_n", "evidence_z",
                                                         "params", "payout_ratio")})
            else:
                self.watch[k] = dict(c)
                self._tasks[k] = asyncio.create_task(self._watch(k), name=f"fast-{k[0]}-{k[1]}")
        if want:
            trusted = [c for c in pool[:WATCH_MAX] if c.get("model_ok") is not False]
            best = trusted[0] if trusted else pool[0]
            bus.emit("sweep", f"⚡ Fast lane now streaming {len(want)} live prices across "
                              f"{len({k[0] for k in want})} markets — closest to profit: "
                              f"{best['symbol']} {best['contract']} EV {best['ev_eff']:+.2%}")

    def _drop(self, k) -> None:
        self.watch.pop(k, None)
        t = self._tasks.pop(k, None)
        if t and not t.done():
            t.cancel()

    async def stop(self) -> None:
        self._stop.set()
        for k in list(self.watch):
            self._drop(k)

    # ── one live price stream ────────────────────────────────────────────────
    async def _watch(self, k) -> None:
        sym, key = k
        deriv = self.loop.deriv
        while k in self.watch and not self._stop.is_set():
            item = self.watch[k]
            try:
                payload = build_proposal(item["contract"], sym, 1.0, deriv.currency, item["params"])
            except ContractError:
                self._drop(k)
                return
            if self.stream_ok:
                sub = None
                got_price = False
                refused = None
                try:
                    slot = getattr(deriv, "_quote_slot", None)
                    if slot is not None:
                        await slot()             # open streams at Deriv's pace, not all at once
                    sub = await deriv.proposal(payload, subscribe=True)
                    async for frame in sub:
                        if k not in self.watch:
                            break
                        if frame.get("error"):
                            refused = frame["error"]
                            break
                        got_price = True
                        if k in self.watch:
                            self.watch[k]["stream_open"] = True
                        await self._on_price(k, frame.get("proposal") or {})
                except asyncio.CancelledError:
                    raise
                except Exception as exc:  # noqa: BLE001
                    refused = {"code": "error", "message": str(exc)[:120]}
                finally:
                    if k in self.watch:
                        self.watch[k]["stream_open"] = False
                    if sub is not None:
                        try:
                            await sub.unsubscribe()
                        except Exception:  # noqa: BLE001
                            pass
                # Never retry instantly — back off, longer each time Deriv refuses.
                if got_price:
                    self._backoff[k] = 0
                n = self._backoff.get(k, 0) + 1
                self._backoff[k] = n
                wait = min(60.0, 5.0 * (2 ** (n - 1))) if refused else 2.0
                if refused and refused.get("code") == "RateLimit":
                    self._refusals += 1
                    if time.time() - self._refusal_said > 60:
                        self._refusal_said = time.time()
                        bus.emit("error", f"Deriv rate limit: some live price streams refused — "
                                          f"retrying gradually ({self._refusals} refusals so far, "
                                          "orders unaffected)")
                elif refused and refused.get("code") not in (None, "RateLimit"):
                    if n >= 4:                   # e.g. contract not offered — stop watching it
                        self._drop(k)
                        return
                await asyncio.sleep(wait)
            else:
                try:
                    rows = await deriv.quote_many(sym, [{"contract_type": item["contract"],
                                                         "params": item["params"]}], stake=1.0,
                                                  concurrency=1)
                    r = rows[0] if rows else {}
                    if r.get("ok"):
                        await self._on_price(k, {"payout": r["payout"], "ask_price": r["ask_price"],
                                                 "id": r.get("proposal_id")})
                except asyncio.CancelledError:
                    raise
                except Exception:  # noqa: BLE001
                    pass
                await asyncio.sleep(POLL_GAP_S * max(1, len(self.watch)) / 4)

    # ── the hot path ─────────────────────────────────────────────────────────
    async def _on_price(self, k, prop: Dict[str, Any]) -> None:
        t0 = time.perf_counter()
        item = self.watch.get(k)
        if not item:
            return
        try:
            payout = float(prop.get("payout") or 0)
            ask = float(prop.get("ask_price") or 0)
        except (TypeError, ValueError):
            return
        if payout <= 0 or ask <= 0:
            return
        ratio = payout / ask
        self.stats["updates"] += 1
        self.stats["checks"] += 1
        self.stats["checks_window"].append(time.time())
        ev = item["p_eff"] * ratio - 1.0
        prev = item.get("live_ratio")
        item.update(live_ratio=round(ratio, 4), live_ev=round(ev, 4), live_at=time.time(),
                    decide_us=round((time.perf_counter() - t0) * 1e6))
        need = settings.live_min_ev_pct / 100.0
        if prev is not None and abs(prev - ratio) >= 0.005:
            bus.emit("price", f"{k[0]} {item['contract']} payout {prev:.3f}x → {ratio:.3f}x · "
                              f"EV {ev:+.2%} (needs ≥ {need:+.2%})", symbol=k[0], ev=round(ev, 4))
        if ev < need:
            return          # exploration is decided on the timer, comparing all prices
        # Signal!
        self.stats["signals"] += 1
        ok, why = self._gates(k, item, ratio, ev)
        if not ok:
            self.stats["blocked"] += 1
            last = self._gate_said.get(k)
            if not last or last[0] != why or time.time() - last[1] > 60:
                n = last[2] if last and last[0] == why else 0
                bus.emit("gate", f"🛡 {k[0]} {item['contract']} {ratio:.3f}x EV {ev:+.2%} — blocked: {why}"
                                 + (f" (×{n + 1} in the last minute)" if n else ""), symbol=k[0])
                self._gate_said[k] = (why, time.time(), 0)
            else:
                self._gate_said[k] = (why, last[1], last[2] + 1)
            return
        await self._fire(k, item, ratio, ev, t0)

    async def explore_tick(self) -> None:
        """Quiet streams (fixed payouts) don't send updates — check on a timer too."""
        best = max(((k, v) for k, v in self.watch.items() if v.get("live_ev") is not None
                    and v.get("model_ok") is not False), key=lambda kv: kv[1]["live_ev"], default=None)
        if best:
            k, v = best
            try:
                await self._maybe_explore(k, v, v["live_ratio"], v["live_ev"], time.perf_counter())
            except Exception as exc:  # noqa: BLE001
                log.debug("explore tick failed: %s", exc)

    async def _maybe_explore(self, k, item, ratio: float, ev: float, t0: float) -> None:
        """Owner-authorised exploration: minimum stake, EV inside the band, capped per hour."""
        per_hour = int(settings.exploration_per_hour)
        band = max(0.0, settings.exploration_band_pct) / 100.0
        if per_hour <= 0 or ev < -band or item.get("model_ok") is False:
            return
        now = time.time()
        self._explore_times = [t for t in self._explore_times if now - t < 3600]
        if len(self._explore_times) >= per_hour or now < self._explore_next:
            return
        # Only the best-priced setup on the board explores (closest to break-even).
        best = max((v for v in self.watch.values() if v.get("live_ev") is not None
                    and v.get("model_ok") is not False), key=lambda v: v["live_ev"], default=None)
        if best is not None and best is not item and best["live_ev"] > ev + 1e-9:
            return
        ok, why = self._gates(k, item, ratio, ev)
        if not ok:
            return
        self._explore_times.append(now)
        self._explore_next = now + 3600.0 / per_hour          # spread them out
        await self._fire(k, item, ratio, ev, t0, explore=True)

    def _gates(self, k, item, ratio: float, ev: float) -> Tuple[bool, str]:
        sym, key = k
        lp = self.loop
        r = settings.risk
        if not is_allowed(item["contract"]):
            return False, "not in your selected contracts"
        evidence_ok = (item.get("evidence_n", 0) >= 20 and item.get("evidence_z", 0) >= 1.645)
        if item.get("model_ok") is False and not evidence_ok:
            return False, ("pricing model doesn't fit this index (drift/jumps) — a positive EV "
                           "here isn't trustworthy until our own trades prove it")
        live = settings.trading_mode is TradingMode.LIVE
        if live and not getattr(lp.deriv, "is_authenticated", False):
            return False, "LIVE needs a logged-in Deriv account"
        if time.time() < self._cooldown.get(k, 0):
            return False, f"cooldown {self._cooldown[k] - time.time():.0f}s"
        if k in self._firing:
            return False, "order already in flight"
        opens = lp.execution.open_positions
        if len(opens) >= r.max_concurrent_positions:
            return False, f"{len(opens)} open positions (max {r.max_concurrent_positions})"
        if any(p.symbol == sym and p.contract_type == item["contract"] for p in opens):
            return False, "already holding this market+contract"
        bal = float(lp.state.balance or 0)
        if bal <= 0:
            return False, "no balance"
        dd = (-lp.state.daily_pnl / bal * 100) if lp.state.daily_pnl < 0 else 0.0
        if dd >= r.daily_drawdown_limit_pct:
            return False, f"daily loss {dd:.1f}% ≥ limit {r.daily_drawdown_limit_pct}%"
        if lp._stop.is_set() or not lp.state.running:
            return False, "trading stopped"
        return True, ""

    def stake_for(self, p: float, ratio: float) -> float:
        r = settings.risk
        bal = float(self.loop.state.balance or 0)
        b = ratio - 1.0
        kelly = max(0.0, (b * p - (1 - p)) / b) if b > 0 else 0.0
        f = min(kelly, r.kelly_fraction_cap)
        stake = min(bal * f, bal * r.max_risk_per_trade_pct / 100.0, r.max_stake)
        return round(stake, 2)

    async def _fire(self, k, item, ratio: float, ev: float, t0: float, explore: bool = False) -> None:
        sym, key = k
        stake = round(settings.risk.min_stake, 2) if explore else self.stake_for(item["p_eff"], ratio)
        if stake < settings.risk.min_stake:
            self.stats["blocked"] += 1
            bus.emit("gate", f"🛡 {sym} {item['contract']} EV {ev:+.2%} — Kelly stake {stake:.2f} "
                             f"below minimum {settings.risk.min_stake}", symbol=sym)
            return
        self._firing.add(k)
        self._cooldown[k] = time.time() + COOLDOWN_S
        decided_ms = (time.perf_counter() - t0) * 1000
        bus.emit("signal", (f"🧪 EXPLORE {sym} {item['contract']} ({fmt_params(item['params'])}) — "
                            f"closest to break-even: {ratio:.3f}x × p {item['p_eff']:.3f} = EV {ev:+.2%} · "
                            f"minimum stake {stake:.2f} (learning trade, "
                            f"{len(self._explore_times)}/{settings.exploration_per_hour} this hour)")
                 if explore else
                 (f"🎯 SIGNAL {sym} {item['contract']} ({fmt_params(item['params'])}) — live payout "
                  f"{ratio:.3f}x × p {item['p_eff']:.3f} = EV {ev:+.2%} · all guardrails "
                  f"passed in {decided_ms:.1f} ms → firing {stake:.2f}"), symbol=sym)
        lp = self.loop
        trade = {"symbol": sym, "contract_type": item["contract"], "stake": stake,
                 "currency": lp.state.currency, "overrides": dict(item["params"]),
                 "backers": ["fast_lane"],
                 "war_room": {"key": key, "p_model": item.get("p_model"), "p_eff": item["p_eff"],
                              "ev_model": item.get("ev_model"), "ev_eff": round(ev, 4),
                              "evidence_n": item.get("evidence_n", 0), "exploration": explore,
                              "payout_ratio": round(ratio, 4), "lane": "fast"}}
        try:
            pos = await lp.execution.execute(trade)
        finally:
            self._firing.discard(k)
        total_ms = (time.perf_counter() - t0) * 1000
        if pos is None:
            bus.emit("error", f"✖ {sym} {item['contract']} order failed after {total_ms:.0f} ms "
                              "(price moved or Deriv refused)", symbol=sym)
            return
        self.stats["fires"] += 1
        self._fire_ms.append(total_ms)
        self._fire_ms = self._fire_ms[-50:]
        self.stats["last_fire_ms"] = round(total_ms)
        self.stats["avg_fire_ms"] = round(sum(self._fire_ms) / len(self._fire_ms))
        bus.emit("fire", f"⚡ {'PAPER ' if pos.is_paper else ''}BOUGHT {item['contract']} {sym} "
                         f"stake {stake:.2f} at {ratio:.3f}x — signal→order {total_ms:.0f} ms"
                         + (f" · Deriv id {pos.contract_id}" if not pos.is_paper else ""),
                 symbol=sym, ms=round(total_ms))
        lp.state.last_action = (f"⚡ fast lane {'PAPER ' if pos.is_paper else ''}BOUGHT "
                                f"{item['contract']} {sym} in {total_ms:.0f} ms")
        if lp.evolution is not None:
            ctx = MarketContext(timestamp=time.time(), focus_symbol=sym, currency=lp.state.currency)
            ctx.pip_decimals[sym] = item.get("pip", 2)
            res = ConsensusResult(approved=True, direction=item["contract"], trade=trade,
                                  reasons=[f"fast lane {'exploration' if explore else 'edge'}: EV {ev:+.2%}"])
            try:
                await lp.evolution.record_open(pos, ctx, res)
            except Exception as exc:  # noqa: BLE001
                log.debug("fast-lane memory record failed: %s", exc)

    # ── heartbeat ────────────────────────────────────────────────────────────
    async def pulse_forever(self) -> None:
        while not self._stop.is_set():
            await asyncio.sleep(PULSE_S)
            if not self.watch:
                continue
            await self.explore_tick()
            snap = self.snapshot()
            near = snap["nearest"][:3]
            if near:
                bus.emit("pulse", f"⚡ {snap['streams']} live prices · {snap['checks_per_min']} checks/min · "
                                  "nearest (trusted maths): " + " | ".join(
                                      f"{n['symbol']} {n['contract']} {n['ratio']}x EV {n['ev']:+.2%}"
                                      for n in near))

    def snapshot(self) -> Dict[str, Any]:
        now = time.time()
        win = [t for t in self.stats["checks_window"] if now - t < 60]
        self.stats["checks_window"] = win
        near = sorted((v for v in self.watch.values() if v.get("live_ev") is not None
                       and v.get("model_ok") is not False),
                      key=lambda v: v["live_ev"], reverse=True)
        # Open = Deriv is streaming it. A fixed-payout contract (most digits) sends
        # a new price only when the payout changes, so a quiet stream is normal.
        live = sum(1 for v in self.watch.values() if v.get("stream_open"))
        return {"streams": len(self.watch), "streams_live": live, "refusals": self._refusals,
                "streaming": self.stream_ok,
                "checks_per_min": len(win), "updates": self.stats["updates"],
                "signals": self.stats["signals"], "fires": self.stats["fires"],
                "blocked": self.stats["blocked"], "last_fire_ms": self.stats["last_fire_ms"],
                "avg_fire_ms": self.stats["avg_fire_ms"],
                "need_ev": settings.live_min_ev_pct / 100.0,
                "nearest": [{"symbol": v["symbol"], "contract": v["contract"],
                             "ratio": v.get("live_ratio"), "ev": v["live_ev"],
                             "decide_us": v.get("decide_us"),
                             "age_s": round(now - v.get("live_at", now), 1)} for v in near[:8]]}
