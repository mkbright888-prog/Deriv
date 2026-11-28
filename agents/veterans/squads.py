"""
agents.veterans.squads
──────────────────────
Agents 21–40. Each speaks through its squad's huddle; some add a deterministic
guard (post_check) where a hard number must decide, not a mood:

  25 Tick Sniper        makes digit payloads valid (1–10 ticks, legal prediction)
  34 EV Arbitrageur     picks the single highest-EV priced contract — or nothing
  36 Devil's Advocate   VETO — the idea must survive his cross-examination
  37 Fallacy Guard      VETO — digits need a positive EV lower bound AND a pattern
                        that survives multiple-testing correction; streak-based
                        parity/over-under bets are blocked as gambler's fallacy;
                        DIGITDIFF needs a stricter bound for its 1:~16 asymmetry
  38 Autopsy Surgeon    votes against setups matching an active 'avoid' lesson
"""
from __future__ import annotations

import re
from typing import Any, Dict, List, Optional

from config import TaskClass
from core.contracts import ContractError, build_proposal
from core.memory_db import MemoryDB

from agents.schemas import AgentDecision, MarketContext
from agents.veterans import briefs
from agents.veterans.huddle import SquadHuddle, VeteranAgent

_DUE_WORDS = re.compile(r"\b(due|overdue|bound to|has to|must (?:come|flip|turn)|streak (?:will|must) end|reversal is coming)\b", re.I)


def make_huddles() -> Dict[int, SquadHuddle]:
    return {
        6: SquadHuddle(6, TaskClass.FAST_MICRO, briefs.digits_brief),          # Groq
        7: SquadHuddle(7, TaskClass.HEAVY_REASON, briefs.options_brief),       # Nvidia → Gemini
        8: SquadHuddle(8, TaskClass.LARGE_CONTEXT, briefs.intel_brief),        # Gemini → Groq
        9: SquadHuddle(9, TaskClass.HEAVY_REASON, briefs.psych_brief, temperature=0.6),  # Nvidia → Groq
    }


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 6 — Digits Syndicate
# ══════════════════════════════════════════════════════════════════════════════
class MatchesDiffersCryptanalyst(VeteranAgent):
    persona_id = "digits_matchdiff_cryptanalyst"


class OverUnderActuary(VeteranAgent):
    persona_id = "digits_overunder_actuary"


class ParityRunsSavant(VeteranAgent):
    persona_id = "digits_parity_runs_savant"


class MarkovHunter(VeteranAgent):
    persona_id = "digits_markov_hunter"


class TickSniper(VeteranAgent):
    persona_id = "digits_tick_sniper"

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        ct = (d.recommended_contract or "").upper()
        if not ct.startswith("DIGIT"):
            return d
        p = dict((d.extra or {}).get("parameters") or {})
        p["duration_unit"] = "t"
        try:
            dur = int(float(p.get("duration", 1)))
        except (TypeError, ValueError):
            dur = 1
        # Digits settle on the final tick; on a fair RNG extra ticks add exposure,
        # not edge — default to 1 tick and clamp to Deriv's 1–10.
        p["duration"] = min(10, max(1, dur))
        if ct not in ("DIGITEVEN", "DIGITODD") and p.get("barrier") is None:
            top = next((c for c in briefs.digits_brief(ctx).get("best_candidates", [])
                        if c["contract"] == ct and c["prediction"] is not None), None)
            if top:
                p["barrier"] = top["prediction"]
        try:
            build_proposal(ct, ctx.focus_symbol or "R_100", 1.0, ctx.currency, p)
        except ContractError as exc:
            d.approval = False
            d.reasoning = f"Payload invalid ({exc}). " + d.reasoning
        d.extra["parameters"] = p
        return d


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 7 — Options Veterans
# ══════════════════════════════════════════════════════════════════════════════
class BarrierArchitect(VeteranAgent):
    persona_id = "options_barrier_architect"


class RangeSniper(VeteranAgent):
    persona_id = "options_range_sniper"


class RiseFallTactician(VeteranAgent):
    persona_id = "options_risefall_tactician"


class GreeksGod(VeteranAgent):
    persona_id = "options_greeks_god"


class HighLowTickQuant(VeteranAgent):
    persona_id = "options_highlow_tick_quant"


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 8 — External Intelligence & Memory
# ══════════════════════════════════════════════════════════════════════════════
class MacroSentimentScraper(VeteranAgent):
    persona_id = "intel_macro_sentiment"


class HistoryArchaeologist(VeteranAgent):
    persona_id = "intel_history_archaeologist"


class RegimeDetective(VeteranAgent):
    persona_id = "intel_regime_detective"


class EVArbitrageur(VeteranAgent):
    persona_id = "intel_ev_arbitrageur"
    MIN_EV = 0.005                     # +0.5% per unit staked, after estimation shrinkage

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        board = briefs.ev_leaderboard(ctx)
        if not board:
            d.approval = False
            d.recommended_contract = ""
            d.reasoning = ("No live payouts priced this cycle — I can't prove positive EV, so the "
                           "ledger says no. " + d.reasoning)
            d.extra["chosen"] = None
            return d
        best = board[0]
        lb = best.get("ev_lower_bound_per_1")
        ok = best["ev_per_1"] > self.MIN_EV and (lb is None or lb > -0.02)
        d.approval = ok
        d.confidence = max(0.0, min(100.0, 50.0 + best["ev_per_1"] * 500.0))
        d.recommended_asset = ctx.focus_symbol or ""
        d.recommended_contract = best["contract"] if ok else ""
        d.extra["parameters"] = dict(best["params"])
        d.extra["chosen"] = {"contract": best["contract"], "params": dict(best["params"]),
                             "ev_per_1": best["ev_per_1"], "p": best["p"],
                             "payout_ratio": best["payout_ratio"], "source": best["source"]} if ok else None
        d.extra["leaderboard"] = board[:5]
        d.reasoning = (f"EV board leader: {best['contract']} {best['params']} at "
                       f"{best['ev_per_1']:+.2%} per unit (p={best['p']}, payout {best['payout_ratio']}x) → "
                       f"{'TRADE IT' if ok else 'nothing clears the bar'}. " + d.reasoning)
        return d


class Chronomancer(VeteranAgent):
    persona_id = "intel_chronomancer"


# ══════════════════════════════════════════════════════════════════════════════
#  Squad 9 — War Room Psychology & Evolution
# ══════════════════════════════════════════════════════════════════════════════
class DevilsAdvocate(VeteranAgent):
    """VETO. approval=true means the favourite survived his cross-examination."""
    persona_id = "warroom_devils_advocate"
    is_veto = True

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        if d.error:
            return d                    # failed huddle stays a veto — never flip to yes
        if briefs.room_favourite(ctx) is None:
            # Nothing to attack → don't block the room on an empty docket.
            d.approval = True
            d.confidence = max(d.confidence, 50.0)
            d.reasoning = "No favourite on the table to roast. " + d.reasoning
        return d


class FallacyGuard(VeteranAgent):
    """VETO. Blocks digit trades without proven edge and streak-driven bets."""
    persona_id = "warroom_fallacy_guard"
    is_veto = True

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        fav = briefs.room_favourite(ctx)
        verdict = self.judge(fav, ctx)
        d.approval = verdict["approve"]
        d.confidence = verdict["confidence"]
        d.extra["guard"] = verdict
        d.reasoning = verdict["why"] + " " + d.reasoning
        return d

    @staticmethod
    def judge(fav: Optional[Dict[str, Any]], ctx: MarketContext) -> Dict[str, Any]:
        if not fav:
            return {"approve": True, "confidence": 60.0, "why": "Nothing proposed — nothing to guard."}
        ct = str(fav.get("contract", "")).upper()
        if fav.get("ev_eff") is not None:
            return FallacyGuard._judge_policy(fav, ct, ctx)
        if not ct.startswith("DIGIT"):
            ev = fav.get("ev_per_1")
            if ev is not None and ev <= 0:
                return {"approve": False, "confidence": 90.0,
                        "why": f"VETO: {ct} has non-positive EV ({ev:+.2%})."}
            return {"approve": True, "confidence": 70.0, "why": f"{ct} isn't a digit bet; no fallacy flags."}
        dig = briefs.digits_brief(ctx)
        params = fav.get("params") or {}
        b = params.get("barrier")
        row = next((c for c in dig.get("best_candidates", [])
                    if c["contract"] == ct and c["prediction"] == (int(b) if b is not None else None)), None)
        if row is None or row.get("payout_ratio") is None:
            return {"approve": False, "confidence": 95.0,
                    "why": "VETO: no live payout priced for this digit bet, so its EV is unproven."}
        payout = row["payout_ratio"]
        # Path 1 — payout mispricing: positive EV even on a perfectly fair RNG.
        ev_uniform = row["p_uniform"] * payout - 1.0
        if ev_uniform > 0:
            return {"approve": True, "confidence": 85.0,
                    "why": f"{ct} pays {payout}x vs fair {1 / row['p_uniform']:.2f}x — positive EV "
                           f"({ev_uniform:+.2%}) even on a fair RNG; no pattern needed."}
        # Path 2 — a genuine non-random pattern with a positive EV lower bound.
        reasons: List[str] = []
        z = 2.5 if ct == "DIGITDIFF" else 2.0      # DIFF: lose 1 to win ~0.06 → stricter
        lb = (row["p_estimate"] - z * row["p_sd"]) * payout - 1.0
        if lb <= 0:
            reasons.append(f"EV lower bound {lb:+.2%} ≤ 0 at {z}σ "
                           f"(p̂={row['p_estimate']}, breakeven={row.get('breakeven_p')})")
        if not dig.get("verdict", "").startswith("non-random"):
            reasons.append("pattern does not survive multiple-testing correction "
                           f"(min p={dig.get('min_p_value')}, need < {dig.get('corrected_significance_level')})")
        if ct in ("DIGITEVEN", "DIGITODD", "DIGITOVER", "DIGITUNDER"):
            text = " ".join(str(x) for x in (fav.get("reasoning"), fav.get("why")) if x)
            runs = ((dig.get("windows") or {}).get("200") or {}).get("parity_runs") or {}
            if _DUE_WORDS.search(text) and (runs.get("p") is None or runs["p"] >= 0.05):
                reasons.append("argument says a streak is 'due' to reverse, but the runs test shows "
                               "independence — gambler's fallacy")
        if reasons:
            return {"approve": False, "confidence": 95.0, "why": "VETO: " + "; ".join(reasons) + "."}
        return {"approve": True, "confidence": 75.0,
                "why": f"{ct}: significant pattern with positive EV lower bound ({lb:+.2%})."}


    @staticmethod
    def _judge_policy(fav: Dict[str, Any], ct: str, ctx: MarketContext) -> Dict[str, Any]:
        """A War Room pick: already priced and evidence-adjusted — guard the reasoning."""
        from config import TradingMode, settings
        text = " ".join(str(x) for x in (fav.get("reasoning"), fav.get("why")) if x)
        if ct in ("DIGITEVEN", "DIGITODD", "DIGITOVER", "DIGITUNDER") and _DUE_WORDS.search(text):
            runs = ((briefs.digits_brief(ctx).get("windows") or {}).get("200") or {}).get("parity_runs") or {}
            if runs.get("p") is None or runs["p"] >= 0.05:
                return {"approve": False, "confidence": 95.0,
                        "why": "VETO: the floor's case says a streak is 'due' but the runs test "
                               "shows independence — gambler's fallacy."}
        if fav.get("exploration"):
            if settings.trading_mode is TradingMode.LIVE:
                return {"approve": False, "confidence": 99.0,
                        "why": "VETO: exploration trades are paper-only; this edge isn't proven."}
            return {"approve": True, "confidence": 60.0,
                    "why": f"PAPER exploration of {ct}: EV_eff {fav['ev_eff']:+.2%} is inside the "
                           f"band at minimum stake — a learning trade, not a claimed edge."}
        if fav["ev_eff"] <= 0:
            return {"approve": False, "confidence": 95.0,
                    "why": f"VETO: {ct} evidence-adjusted EV {fav['ev_eff']:+.2%} ≤ 0."}
        return {"approve": True, "confidence": 80.0,
                "why": f"{ct}: proven edge EV_eff {fav['ev_eff']:+.2%} "
                       f"({'payout mispricing' if fav.get('mispriced') else str(fav.get('evidence_n')) + ' trades, z=' + str(fav.get('evidence_z'))})."}


class AutopsySurgeon(VeteranAgent):
    persona_id = "warroom_autopsy_surgeon"

    def post_check(self, d: AgentDecision, ctx: MarketContext) -> AgentDecision:
        fav = briefs.room_favourite(ctx)
        rules = (ctx.extra.get("history") or {}).get("rules") or []
        ind = ctx.extra.get("entry_indicators") or {}
        if fav:
            for r in rules:
                if r.get("action") != "avoid":
                    continue
                if r.get("contract_type") and r["contract_type"] != str(fav.get("contract", "")).upper():
                    continue
                if r.get("symbol") and r["symbol"] != ctx.focus_symbol:
                    continue
                if not r.get("condition") or MemoryDB.rule_matches(r, ind):
                    d.approval = False
                    d.confidence = max(d.confidence, 85.0)
                    d.extra["matched_rule"] = r.get("rule_text")
                    d.reasoning = f"Matches a past autopsy lesson: “{r.get('rule_text')}”. " + d.reasoning
                    break
        return d


class EvolutionEngineer(VeteranAgent):
    persona_id = "warroom_evolution_engineer"


class FloorBoss(VeteranAgent):
    persona_id = "warroom_floor_boss"


SQUAD6 = [MatchesDiffersCryptanalyst, OverUnderActuary, ParityRunsSavant, MarkovHunter, TickSniper]
SQUAD7 = [BarrierArchitect, RangeSniper, RiseFallTactician, GreeksGod, HighLowTickQuant]
SQUAD8 = [MacroSentimentScraper, HistoryArchaeologist, RegimeDetective, EVArbitrageur, Chronomancer]
SQUAD9 = [DevilsAdvocate, FallacyGuard, AutopsySurgeon, EvolutionEngineer, FloorBoss]
VETERAN_CLASSES = SQUAD6 + SQUAD7 + SQUAD8 + SQUAD9


def build_veterans(router) -> List[VeteranAgent]:
    huddles = make_huddles()
    return [cls(router, huddles[_squad_of(cls)]) for cls in VETERAN_CLASSES]


def _squad_of(cls) -> int:
    from agents.veterans.personas import BY_ID
    return BY_ID[cls.persona_id].squad
