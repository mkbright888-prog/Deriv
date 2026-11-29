"""
engine.evolution_engine
───────────────────────
The room learns from every trade.

  open   → the trade, the entry snapshot (digits, ticks, indicators, regime), the
           debate transcript and all 40 votes go into the trade memory
  close  → (in the background, never blocking the loop)
           1. fetch the actual tick path from entry to exit
           2. grade every vote and update credibility (multiplicative weights,
              clamped 0.1–2.5: confident wrong calls cost the most)
           3. deterministic tick-by-tick reconstruction of what happened
           4. LOSSES: an LLM post-mortem by #38 and #39 — step-by-step, root cause,
              failed assumptions, variance vs. error, accountability statements
              from the agents who backed it, and at most one candidate rule
           5. the rule is validated: its condition may only use indicators that
              were recorded at entry, and an 'avoid' needs statistical support
              from history (≥ 10 prior trades with significantly more losses than
              the model expected) — one losing trade is noise, so otherwise the
              lesson is stored as a low-confidence 'note'
           6. lessons that fired on this trade get feedback (wrong ones retire)
"""
from __future__ import annotations

import asyncio
import json
import math
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional

from config import TaskClass, settings
from core.llm_router import LLMRouterError
from utils.logger import get_logger

from quant import digits_and_options_math as qm

log = get_logger(__name__)

AUTOPSY_SCHEMA = {
    "steps": "array of strings — what happened, in order, citing tick prices/digits",
    "root_cause": "string — the single main reason it lost",
    "verdict": "'variance' (a fair bet that lost) or 'error' (the room misjudged something)",
    "failed_assumptions": "array of strings",
    "accountability": "array of {agent_id: string, statement: string (first person, max 200 chars)}",
    "rule": ("object or null — {action: 'avoid'|'prefer'|'raise_threshold'|'note', "
             "rule_text: string, contract_type: string or '', condition: {all: [[indicator_key, "
             "op ('>','>=','<','<='), number]]} using ONLY keys from entry_indicators, "
             "confidence: number 0-1}"),
}
OPS = (">", ">=", "<", "<=")
MIN_HISTORY_FOR_AVOID = 10


class EvolutionEngine:
    def __init__(self, memory, deriv, router, war_room=None) -> None:
        self.memory = memory
        self.deriv = deriv
        self.router = router
        self.war_room = war_room
        self.autopsies: Deque[Dict[str, Any]] = deque(maxlen=25)
        self._tasks: set = set()
        self.closed = 0

    # ── open ─────────────────────────────────────────────────────────────────
    async def record_open(self, pos, ctx, result) -> Optional[int]:
        if self.memory is None or pos is None:
            return None
        trade = result.trade or {}
        wr = trade.get("war_room") or {}
        last = ctx.extra.get("_wr_session") or (self.war_room.last if self.war_room else {})
        quotes = ctx.ticks.get(pos.symbol) or []
        dec = ctx.pip(pos.symbol)
        try:
            tid = await self.memory.record_trade_open(
                symbol=pos.symbol, contract_type=pos.contract_type,
                mode="paper" if pos.is_paper else "live", stake=pos.stake, payout=pos.payout,
                params=pos.overrides, contract_id=str(pos.contract_id),
                transaction_id=pos.transaction_id, account_id=pos.account_id,
                entry_spot=pos.entry_spot,
                consensus={"weighted": result.weighted_confidence, "threshold": result.threshold,
                           "reasons": result.reasons[:6], "war_room": wr,
                           "matched_rule": (last.get("final") or {}).get("matched_rule")},
                indicators=ctx.extra.get("entry_indicators") or {},
                digits=[qm.last_digit(q, dec) for q in quotes[-200:]],
                ticks={"entry": quotes[-50:], "decimals": dec},
                regime=(last.get("regime") or {}) | {"macro": last.get("macro_risk")},
                debate=(last.get("debate") or {}).get("transcript") or [],
                opened_at=pos.entry_time)
            votes = [{"agent_id": d.agent_id, "approval": d.approval, "confidence": d.confidence,
                      "error": d.error, "recommended_contract": d.recommended_contract,
                      "reasoning": d.reasoning}
                     for d in ctx.prior_decisions if d.agent_id != "execution_sniper"]
            await self.memory.record_votes(tid, votes)
        except Exception as exc:  # noqa: BLE001
            log.warning("Couldn't record trade in memory: %s", exc)
            return None
        pos.memory_id = tid
        return tid

    # ── close ────────────────────────────────────────────────────────────────
    async def on_close(self, pos) -> None:
        if self.memory is None or not getattr(pos, "memory_id", None):
            return
        t = asyncio.create_task(self._close(pos), name=f"autopsy-{pos.memory_id}")
        self._tasks.add(t)
        t.add_done_callback(self._tasks.discard)

    async def drain(self) -> None:
        if self._tasks:
            await asyncio.gather(*list(self._tasks), return_exceptions=True)

    async def _close(self, pos) -> None:
        tid = pos.memory_id
        try:
            path = await self._tick_path(pos)
            await self.memory.record_trade_close(
                tid, profit=float(pos.profit), sell_price=pos.stake + float(pos.profit),
                exit_spot=pos.exit_spot, closed_at=pos.closed_time,
                ticks={"path": path["prices"], "times": path["times"], "decimals": path["decimals"]})
            weights = await self.memory.update_credibility_for_trade(
                tid, pnl_ratio=float(pos.profit) / pos.stake if pos.stake else None)
            trade = await self.memory.get_trade(tid)
            recon = reconstruct(trade, path)
            won = float(pos.profit) > 0
            if won:
                autopsy = {"result": "win", "reconstruction": recon,
                           "summary": recon["headline"], "verdict": "win"}
            else:
                autopsy = await self._post_mortem(trade, recon)
            autopsy["credibility_changes"] = _top_changes(trade, weights)
            await self.memory.attach(tid, autopsy=autopsy)
            rid = (trade.get("consensus") or {}).get("matched_rule")
            if rid:
                await self.memory.rule_feedback(int(rid), helped=won)
            self.closed += 1
            try:
                from engine.events import bus
                txt = autopsy.get("summary") or autopsy.get("root_cause") or ""
                bus.emit("learn", f"🧠 Post-mortem #{tid} {pos.contract_type} {pos.symbol}: {txt[:200]}"
                                  + (f" · lesson saved ({autopsy['rule_saved']['action']})"
                                     if autopsy.get("rule_saved") else ""), symbol=pos.symbol)
            except Exception:  # noqa: BLE001
                pass
            self.autopsies.appendleft({
                "trade_id": tid, "time": time.time(), "symbol": pos.symbol,
                "contract": pos.contract_type, "profit": round(float(pos.profit), 2),
                "won": won, "summary": autopsy.get("summary") or autopsy.get("root_cause", ""),
                "verdict": autopsy.get("verdict"), "steps": autopsy.get("steps", [])[:8],
                "accountability": autopsy.get("accountability", [])[:6],
                "rule": autopsy.get("rule_saved"), "credibility": autopsy["credibility_changes"]})
        except Exception as exc:  # noqa: BLE001
            log.warning("Post-trade learning failed for trade %s: %s", tid, exc)

    async def _tick_path(self, pos) -> Dict[str, Any]:
        start = int(pos.entry_time) - 2
        end = int(pos.closed_time or time.time()) + 2
        dec = 2
        try:
            syms = await self.deriv.active_symbols("brief")
            for s in syms:
                if s.get("symbol") == pos.symbol and s.get("pip"):
                    dec = max(0, int(round(-math.log10(float(s["pip"])))))
        except Exception:  # noqa: BLE001
            pass
        try:
            resp = await self.deriv.ticks_history(pos.symbol, count=5000, start=start,
                                                  end=str(end), style="ticks")
            h = resp.get("history") or {}
            prices = [float(p) for p in h.get("prices") or []]
            times = [int(t) for t in h.get("times") or []]
        except Exception as exc:  # noqa: BLE001
            log.debug("tick path for %s failed: %s", pos.symbol, exc)
            prices, times = [], []
        if not prices and pos.entry_spot is not None:
            prices = [p for p in (pos.entry_spot, pos.exit_spot) if p is not None]
            times = [int(pos.entry_time), int(pos.closed_time or time.time())][:len(prices)]
        return {"prices": prices[:400], "times": times[:400], "decimals": dec}

    # ── the LLM post-mortem (losses only) ────────────────────────────────────
    async def _post_mortem(self, trade: Dict[str, Any], recon: Dict[str, Any]) -> Dict[str, Any]:
        wr = (trade.get("consensus") or {}).get("war_room") or {}
        backers = [v for v in trade.get("votes", []) if v.get("approval") and not v.get("abstained")]
        backers.sort(key=lambda v: float(v.get("confidence") or 0), reverse=True)
        history = await self.memory.query_trades(symbol=trade["symbol"],
                                                 contract_type=trade["contract_type"], limit=200)
        prior = [t for t in history if t["id"] != trade["id"]]
        hist = _excess_losses(prior, wr.get("key"))
        ind = trade.get("indicators") or {}
        base = {"result": "loss", "reconstruction": recon, "history": hist}
        system = (
            "You are #38 “The Autopsy Surgeon” with #39 “The Evolution Engineer” of a 40-agent "
            "Deriv trading desk. Perform a blunt, numerate post-mortem of a LOSING trade. "
            "Separate variance (a fairly priced bet that simply lost) from error (the room "
            "misjudged price, timing, barrier, or ignored a lesson). Each backer writes one "
            "first-person accountability line. Propose at most ONE rule, only if a pattern "
            "plausibly repeats; for pure variance propose a 'note' or null. Conditions may only "
            "use the entry_indicators keys given. Respond ONLY with the JSON object described."
        )
        user = json.dumps({
            "trade": {k: trade.get(k) for k in ("id", "symbol", "contract_type", "params", "stake",
                                                 "payout", "profit", "entry_spot", "exit_spot",
                                                 "hour_utc", "mode")},
            "pricing_at_entry": wr, "reconstruction": recon,
            "entry_indicators": ind, "regime": trade.get("regime"),
            "debate": (trade.get("debate") or [])[:10],
            "backers": [{"agent_id": v["agent_id"], "confidence": v.get("confidence"),
                         "reasoning": (v.get("reasoning") or "")[:160]} for v in backers[:8]],
            "history_same_contract": hist,
        }, default=str)
        try:
            res = await self.router.route_json_full(
                task=TaskClass.HEAVY_REASON, system=system, user=user,
                schema_hint=AUTOPSY_SCHEMA, temperature=0.3, max_tokens=1800)
            data = res.data if isinstance(res.data, dict) else {}
        except LLMRouterError as exc:
            log.info("Autopsy LLM unavailable: %s", exc)
            return {**base, "summary": recon["headline"], "verdict": recon["verdict_hint"],
                    "steps": recon["steps"], "error": str(exc)[:160]}
        valid_ids = {v["agent_id"] for v in trade.get("votes", [])}
        out = {**base,
               "steps": [str(s)[:240] for s in (data.get("steps") or [])][:10] or recon["steps"],
               "root_cause": str(data.get("root_cause") or "")[:400],
               "verdict": "error" if str(data.get("verdict", "")).lower() == "error" else "variance",
               "failed_assumptions": [str(s)[:200] for s in (data.get("failed_assumptions") or [])][:6],
               "accountability": [{"agent_id": a["agent_id"], "statement": str(a.get("statement", ""))[:220]}
                                  for a in (data.get("accountability") or [])
                                  if isinstance(a, dict) and a.get("agent_id") in valid_ids][:8],
               "provider": res.provider.value, "model": res.model}
        out["summary"] = out["root_cause"] or recon["headline"]
        rule = validate_rule(data.get("rule"), ind, trade, hist)
        if rule:
            try:
                rid = await self.memory.add_rule(source_trade_id=trade["id"],
                                                 author_agent="warroom_evolution_engineer", **rule)
                out["rule_saved"] = {**rule, "id": rid}
            except Exception as exc:  # noqa: BLE001
                out["rule_error"] = str(exc)[:160]
        return out

    def snapshot(self) -> Dict[str, Any]:
        return {"closed_reviewed": self.closed, "pending": len(self._tasks),
                "autopsies": list(self.autopsies)[:12]}


# ── deterministic helpers ────────────────────────────────────────────────────
def reconstruct(trade: Dict[str, Any], path: Dict[str, Any]) -> Dict[str, Any]:
    """Tick-by-tick account of the trade, no LLM."""
    ct = str(trade.get("contract_type", "")).upper()
    params = trade.get("params") or {}
    prices = path.get("prices") or []
    dec = int(path.get("decimals") or 2)
    entry = trade.get("entry_spot")
    exit_ = trade.get("exit_spot") or (prices[-1] if prices else None)
    steps: List[str] = []
    for i, p in enumerate(prices[:12]):
        prev = prices[i - 1] if i else entry
        mv = f"{p - prev:+.{dec}f}" if prev is not None else ""
        steps.append(f"tick {i}: {p:.{dec}f} (digit {qm.last_digit(p, dec)}) {mv}".strip())
    won = (trade.get("profit") or 0) > 0
    wr = (trade.get("consensus") or {}).get("war_room") or {}
    p_model = wr.get("p_model")
    if ct.startswith("DIGIT") and exit_ is not None:
        d = qm.last_digit(float(exit_), dec)
        headline = f"{ct} {params.get('barrier', '')}: final digit {d} → {'win' if won else 'loss'}"
    elif entry is not None and exit_ is not None:
        headline = (f"{ct}: entry {float(entry):.{dec}f} → exit {float(exit_):.{dec}f} "
                    f"({float(exit_) - float(entry):+.{dec}f}) → {'win' if won else 'loss'}")
    else:
        headline = f"{ct}: {'win' if won else 'loss'} (no tick path available)"
    hi = max(prices) if prices else None
    lo = min(prices) if prices else None
    hint = "variance" if (p_model is not None and 0.3 <= float(p_model) <= 0.97) else "unclear"
    return {"headline": headline, "steps": steps, "ticks_seen": len(prices),
            "path_high": hi, "path_low": lo, "p_model_at_entry": p_model,
            "verdict_hint": hint,
            "odds_note": (f"the model gave this a {float(p_model):.0%} chance — a loss "
                          f"was expected {1 - float(p_model):.0%} of the time")
                         if p_model is not None else None}


def _excess_losses(prior: List[Dict[str, Any]], key: Optional[str]) -> Dict[str, Any]:
    n = losses = 0
    expected = var = 0.0
    for t in prior:
        if t.get("win") is None:
            continue
        wr = (t.get("consensus") or {}).get("war_room") or {}
        if key and wr.get("key") != key:
            continue
        p = wr.get("p_model")
        if p is None:
            continue
        p = float(p)
        n += 1
        losses += 0 if t["win"] else 1
        expected += 1 - p
        var += p * (1 - p)
    z = (losses - expected) / math.sqrt(var) if var > 0 else 0.0
    return {"key": key, "prior_trades": n, "losses": losses,
            "expected_losses": round(expected, 2), "excess_loss_z": round(z, 2)}


def validate_rule(raw: Any, indicators: Dict[str, Any], trade: Dict[str, Any],
                  hist: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Accept a proposed lesson only in a form the room can check and trust."""
    if not isinstance(raw, dict):
        return None
    action = str(raw.get("action") or "").lower()
    if action not in ("avoid", "prefer", "raise_threshold", "note"):
        return None
    text = str(raw.get("rule_text") or "").strip()[:300]
    if len(text) < 8:
        return None
    clauses = []
    for c in ((raw.get("condition") or {}).get("all") or []) if isinstance(raw.get("condition"), dict) else []:
        if not (isinstance(c, (list, tuple)) and len(c) == 3):
            continue
        key, op, val = c
        if key in indicators and op in OPS:
            try:
                clauses.append([str(key), op, float(val)])
            except (TypeError, ValueError):
                continue
    try:
        conf = float(raw.get("confidence", 0.4))
    except (TypeError, ValueError):
        conf = 0.4
    conf = max(0.05, min(0.9, conf))
    ct = str(raw.get("contract_type") or trade.get("contract_type") or "").upper() or None
    # One loss is noise: 'avoid' / 'raise_threshold' need statistical support.
    supported = (hist.get("prior_trades", 0) >= MIN_HISTORY_FOR_AVOID and
                 hist.get("excess_loss_z", 0) >= 1.645)
    if action in ("avoid", "raise_threshold") and not supported:
        action, conf = "note", min(conf, 0.25)
        text = f"[unconfirmed — 1 loss] {text}"
    return {"rule_text": text, "action": action, "symbol": trade.get("symbol"),
            "contract_type": ct, "condition": {"all": clauses} if clauses else None,
            "confidence": round(conf, 3)}


def _top_changes(trade: Dict[str, Any], weights: Dict[str, float]) -> List[Dict[str, Any]]:
    before = {v["agent_id"]: float(v.get("weight_at_vote") or 1.0) for v in trade.get("votes", [])}
    rows = [{"agent_id": a, "before": round(before.get(a, 1.0), 3), "after": w,
             "delta": round(w - before.get(a, 1.0), 3)} for a, w in weights.items()]
    rows.sort(key=lambda r: abs(r["delta"]), reverse=True)
    return rows[:8]
