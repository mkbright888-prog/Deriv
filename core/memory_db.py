"""
core.memory_db
──────────────
The War Room's long-term memory: every executed trade with its tick stream,
last-digit sequence, indicators, debate transcript, per-agent votes and outcome;
the live credibility weight of all 40 agents; and the evolution-rules library
the agents write after post-mortems.

Backends — same API, same SQL:
  * SQLite    data/swarm_memory.db (local runs, Termux, tests)
  * Postgres  when DATABASE_URL is set (the cloud bot: Render's disk is wiped on
              every restart, so a SQLite file there would lose all history)

`evolution_rules.json` is an export/import of the rules table (handy to read,
diff or back up); the database stays the source of truth.

All methods are async. SQLite calls run in a worker thread so the event loop
never blocks.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import sqlite3
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

from utils.logger import get_logger

log = get_logger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_SQLITE = PROJECT_ROOT / "data" / "swarm_memory.db"
DEFAULT_RULES_JSON = PROJECT_ROOT / "data" / "evolution_rules.json"

CRED_MIN, CRED_MAX, CRED_START = 0.1, 2.5, 1.0

# ── schema (portable: TEXT for JSON, REAL, INTEGER; PK differs per backend) ──
_TABLES = {
    "trades": """
        CREATE TABLE IF NOT EXISTS trades (
            id {PK},
            contract_id TEXT, transaction_id TEXT, account_id TEXT,
            mode TEXT NOT NULL,                 -- paper | live
            symbol TEXT NOT NULL, contract_type TEXT NOT NULL,
            params TEXT,                        -- JSON: duration, barrier, multiplier…
            stake REAL, payout REAL, buy_price REAL, sell_price REAL,
            profit REAL, win INTEGER,           -- NULL while open
            entry_spot REAL, exit_spot REAL,
            opened_at REAL NOT NULL, closed_at REAL,
            hour_utc INTEGER, weekday_utc INTEGER,
            consensus TEXT,                     -- JSON: weighted, threshold, tally
            indicators TEXT,                    -- JSON snapshot at entry (entropy, z…)
            digits TEXT,                        -- JSON list: last-digit sequence at entry
            ticks TEXT,                         -- JSON: entry ticks + ticks during trade
            regime TEXT,                        -- JSON: volatility/macro regime
            debate TEXT,                        -- JSON list of War Room messages
            autopsy TEXT                        -- JSON post-mortem
        )""",
    "votes": """
        CREATE TABLE IF NOT EXISTS votes (
            id {PK},
            trade_id INTEGER NOT NULL,
            agent_id TEXT NOT NULL,
            approval INTEGER, confidence REAL, abstained INTEGER,
            recommended_contract TEXT, reasoning TEXT,
            weight_at_vote REAL,
            correct INTEGER                     -- set when the trade closes
        )""",
    "agent_credibility": """
        CREATE TABLE IF NOT EXISTS agent_credibility (
            agent_id TEXT PRIMARY KEY,
            weight REAL NOT NULL,
            correct_calls INTEGER NOT NULL DEFAULT 0,
            wrong_calls INTEGER NOT NULL DEFAULT 0,
            updated_at REAL NOT NULL
        )""",
    "evolution_rules": """
        CREATE TABLE IF NOT EXISTS evolution_rules (
            id {PK},
            created_at REAL NOT NULL,
            symbol TEXT,                        -- NULL = any symbol
            contract_type TEXT,                 -- NULL = any contract
            rule_text TEXT NOT NULL,            -- human-readable lesson
            condition TEXT,                     -- JSON machine-checkable condition
            action TEXT NOT NULL,               -- avoid | prefer | raise_threshold | note
            source_trade_id INTEGER,
            author_agent TEXT,
            confidence REAL NOT NULL DEFAULT 0.5,
            times_triggered INTEGER NOT NULL DEFAULT 0,
            times_helped INTEGER NOT NULL DEFAULT 0,
            active INTEGER NOT NULL DEFAULT 1
        )""",
}
_INDEXES = [
    "CREATE INDEX IF NOT EXISTS ix_trades_sym_ct ON trades(symbol, contract_type)",
    "CREATE INDEX IF NOT EXISTS ix_trades_closed ON trades(closed_at)",
    "CREATE INDEX IF NOT EXISTS ix_votes_trade ON votes(trade_id)",
    "CREATE INDEX IF NOT EXISTS ix_votes_agent ON votes(agent_id)",
    "CREATE INDEX IF NOT EXISTS ix_rules_scope ON evolution_rules(symbol, contract_type, active)",
]
_JSON_COLS = {"params", "consensus", "indicators", "digits", "ticks", "regime",
              "debate", "autopsy", "condition"}


def _j(v: Any) -> Optional[str]:
    return None if v is None else json.dumps(v, default=str)


def _row(d: Dict[str, Any]) -> Dict[str, Any]:
    out = dict(d)
    for k in _JSON_COLS & out.keys():
        if isinstance(out[k], str):
            try:
                out[k] = json.loads(out[k])
            except ValueError:
                pass
    for k in ("win", "approval", "abstained", "correct", "active"):
        if k in out and out[k] is not None:
            out[k] = bool(out[k])
    return out


# ══════════════════════════════════════════════════════════════════════════════
#  Backend adapters
# ══════════════════════════════════════════════════════════════════════════════
class _SQLite:
    pk = "INTEGER PRIMARY KEY AUTOINCREMENT"

    def __init__(self, path: Path) -> None:
        self.path = path
        self._conn: Optional[sqlite3.Connection] = None
        self._lock = asyncio.Lock()

    def _open(self) -> sqlite3.Connection:
        if self._conn is None:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self._conn = sqlite3.connect(str(self.path), check_same_thread=False)
            self._conn.row_factory = sqlite3.Row
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
        return self._conn

    async def execute(self, sql: str, args: Sequence[Any] = ()) -> None:
        async with self._lock:
            await asyncio.to_thread(self._exec, sql, args)

    def _exec(self, sql: str, args: Sequence[Any]) -> None:
        c = self._open()
        c.execute(sql, tuple(args))
        c.commit()

    async def fetch(self, sql: str, args: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        async with self._lock:
            return await asyncio.to_thread(self._fetch, sql, args)

    def _fetch(self, sql: str, args: Sequence[Any]) -> List[Dict[str, Any]]:
        c = self._open()
        cur = c.execute(sql, tuple(args))
        rows = [dict(r) for r in cur.fetchall()]
        c.commit()                       # for INSERT … RETURNING
        return rows

    async def close(self) -> None:
        if self._conn is not None:
            await asyncio.to_thread(self._conn.close)
            self._conn = None


class _Postgres:
    pk = "BIGSERIAL PRIMARY KEY"

    def __init__(self, url: str) -> None:
        self.url = url
        self._pool = None

    async def _p(self):
        if self._pool is None:
            import asyncpg
            self._pool = await asyncpg.create_pool(self.url, min_size=1, max_size=3,
                                                   command_timeout=20)
        return self._pool

    @staticmethod
    def _convert(sql: str) -> str:
        """`?` placeholders → `$1, $2, …` (none of our SQL uses literal '?')."""
        out, n = [], 0
        for ch in sql:
            if ch == "?":
                n += 1
                out.append(f"${n}")
            else:
                out.append(ch)
        return "".join(out)

    async def execute(self, sql: str, args: Sequence[Any] = ()) -> None:
        pool = await self._p()
        async with pool.acquire() as c:
            await c.execute(self._convert(sql), *args)

    async def fetch(self, sql: str, args: Sequence[Any] = ()) -> List[Dict[str, Any]]:
        pool = await self._p()
        async with pool.acquire() as c:
            return [dict(r) for r in await c.fetch(self._convert(sql), *args)]

    async def close(self) -> None:
        if self._pool is not None:
            await self._pool.close()
            self._pool = None


# ══════════════════════════════════════════════════════════════════════════════
#  MemoryDB
# ══════════════════════════════════════════════════════════════════════════════
class MemoryDB:
    def __init__(self, database_url: Optional[str] = None,
                 sqlite_path: Path = DEFAULT_SQLITE,
                 rules_json_path: Path = DEFAULT_RULES_JSON) -> None:
        url = database_url if database_url is not None else os.environ.get("DATABASE_URL", "")
        self.db = _Postgres(url) if url else _SQLite(sqlite_path)
        self.backend = "postgres" if url else "sqlite"
        self.rules_json_path = rules_json_path
        self._ready = False

    async def init(self) -> None:
        if self._ready:
            return
        for ddl in _TABLES.values():
            ddl = ddl.replace("{PK}", self.db.pk)
            if self.backend == "postgres":
                # Postgres REAL is single precision (~7 digits) — it would round
                # timestamps and prices like 43687.8972. SQLite REAL is double.
                ddl = ddl.replace(" REAL", " DOUBLE PRECISION")
            await self.db.execute(ddl)
        for ix in _INDEXES:
            await self.db.execute(ix)
        self._ready = True
        log.info("Trade memory ready (%s).", self.backend)

    async def close(self) -> None:
        await self.db.close()

    # ── trades ───────────────────────────────────────────────────────────────
    async def record_trade_open(self, *, symbol: str, contract_type: str, mode: str,
                                stake: float, payout: Optional[float] = None,
                                params: Optional[Dict[str, Any]] = None,
                                contract_id: Optional[str] = None,
                                transaction_id: Optional[str] = None,
                                account_id: Optional[str] = None,
                                entry_spot: Optional[float] = None,
                                consensus: Optional[Dict[str, Any]] = None,
                                indicators: Optional[Dict[str, Any]] = None,
                                digits: Optional[Sequence[int]] = None,
                                ticks: Optional[Dict[str, Any]] = None,
                                regime: Optional[Dict[str, Any]] = None,
                                debate: Optional[List[Dict[str, Any]]] = None,
                                opened_at: Optional[float] = None) -> int:
        await self.init()
        t = opened_at or time.time()
        tm = time.gmtime(t)
        rows = await self.db.fetch(
            """INSERT INTO trades (contract_id, transaction_id, account_id, mode, symbol,
                   contract_type, params, stake, payout, buy_price, entry_spot, opened_at,
                   hour_utc, weekday_utc, consensus, indicators, digits, ticks, regime, debate)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?) RETURNING id""",
            [contract_id, transaction_id, account_id, mode, symbol, contract_type.upper(),
             _j(params), stake, payout, stake, entry_spot, t, tm.tm_hour, tm.tm_wday,
             _j(consensus), _j(indicators), _j(list(digits) if digits is not None else None),
             _j(ticks), _j(regime), _j(debate)])
        return int(rows[0]["id"])

    async def record_trade_close(self, trade_id: int, *, profit: float,
                                 sell_price: Optional[float] = None,
                                 exit_spot: Optional[float] = None,
                                 ticks: Optional[Dict[str, Any]] = None,
                                 closed_at: Optional[float] = None) -> None:
        await self.init()
        sets = ["profit=?", "win=?", "sell_price=?", "exit_spot=?", "closed_at=?"]
        args: List[Any] = [profit, 1 if profit > 0 else 0, sell_price, exit_spot,
                           closed_at or time.time()]
        if ticks is not None:
            sets.append("ticks=?")
            args.append(_j(ticks))
        args.append(trade_id)
        await self.db.execute(f"UPDATE trades SET {', '.join(sets)} WHERE id=?", args)
        await self._grade_votes(trade_id, profit > 0)

    async def attach(self, trade_id: int, *, debate: Optional[List[Dict[str, Any]]] = None,
                     autopsy: Optional[Dict[str, Any]] = None) -> None:
        """Add/replace the debate transcript or post-mortem on a trade."""
        await self.init()
        if debate is not None:
            await self.db.execute("UPDATE trades SET debate=? WHERE id=?", [_j(debate), trade_id])
        if autopsy is not None:
            await self.db.execute("UPDATE trades SET autopsy=? WHERE id=?", [_j(autopsy), trade_id])

    async def get_trade(self, trade_id: int, with_votes: bool = True) -> Optional[Dict[str, Any]]:
        await self.init()
        rows = await self.db.fetch("SELECT * FROM trades WHERE id=?", [trade_id])
        if not rows:
            return None
        t = _row(rows[0])
        if with_votes:
            t["votes"] = [_row(v) for v in await self.db.fetch(
                "SELECT * FROM votes WHERE trade_id=? ORDER BY id", [trade_id])]
        return t

    async def query_trades(self, *, symbol: Optional[str] = None,
                           contract_type: Optional[str] = None,
                           mode: Optional[str] = None, closed_only: bool = True,
                           since: Optional[float] = None, limit: int = 200) -> List[Dict[str, Any]]:
        await self.init()
        where, args = [], []
        if symbol:
            where.append("symbol=?"); args.append(symbol)
        if contract_type:
            where.append("contract_type=?"); args.append(contract_type.upper())
        if mode:
            where.append("mode=?"); args.append(mode)
        if closed_only:
            where.append("closed_at IS NOT NULL")
        if since:
            where.append("opened_at>=?"); args.append(since)
        sql = "SELECT * FROM trades" + (f" WHERE {' AND '.join(where)}" if where else "")
        sql += " ORDER BY opened_at DESC LIMIT ?"
        args.append(int(limit))
        return [_row(r) for r in await self.db.fetch(sql, args)]

    async def similar_trades(self, *, symbol: Optional[str], contract_type: Optional[str],
                             barrier: Any = None,
                             conditions: Optional[Dict[str, tuple]] = None,
                             limit: int = 200) -> Dict[str, Any]:
        """
        Agent 32's question: "the last times we traded X on Y when <indicator op
        value>, how did it go?" `conditions` maps an indicator key to (op, value),
        e.g. {"entropy_200": (">", 3.25)}. Filtering happens in Python so it works
        identically on both backends.
        """
        rows = await self.query_trades(symbol=symbol, contract_type=contract_type, limit=limit)
        ops = {">": lambda a, b: a > b, ">=": lambda a, b: a >= b, "<": lambda a, b: a < b,
               "<=": lambda a, b: a <= b, "==": lambda a, b: a == b}
        out = []
        for r in rows:
            if barrier is not None and str((r.get("params") or {}).get("barrier")) != str(barrier):
                continue
            ind = r.get("indicators") or {}
            ok = True
            for key, (op, val) in (conditions or {}).items():
                v = ind.get(key)
                if v is None or not ops[op](float(v), float(val)):
                    ok = False
                    break
            if ok:
                out.append(r)
        return {"matches": out, **_summary(out)}

    async def performance(self, *, group_by: str = "contract_type",
                          symbol: Optional[str] = None, mode: Optional[str] = None,
                          limit: int = 1000) -> Dict[str, Dict[str, Any]]:
        """Win-rate / P&L grouped by contract_type, symbol, hour_utc or weekday_utc."""
        if group_by not in ("contract_type", "symbol", "hour_utc", "weekday_utc"):
            raise ValueError("bad group_by")
        rows = await self.query_trades(symbol=symbol, mode=mode, limit=limit)
        groups: Dict[str, List[Dict[str, Any]]] = {}
        for r in rows:
            groups.setdefault(str(r.get(group_by)), []).append(r)
        return {k: _summary(v) for k, v in sorted(groups.items())}

    # ── votes & credibility ──────────────────────────────────────────────────
    async def record_votes(self, trade_id: int, votes: Iterable[Dict[str, Any]]) -> None:
        """votes: dicts with agent_id, approval, confidence, error/abstained, contract, reasoning."""
        await self.init()
        weights = await self.credibility()
        for v in votes:
            aid = v["agent_id"]
            abstained = bool(v.get("abstained") or v.get("error"))
            await self.db.execute(
                """INSERT INTO votes (trade_id, agent_id, approval, confidence, abstained,
                       recommended_contract, reasoning, weight_at_vote)
                   VALUES (?,?,?,?,?,?,?,?)""",
                [trade_id, aid, 1 if v.get("approval") else 0, float(v.get("confidence") or 0),
                 1 if abstained else 0, v.get("recommended_contract") or "",
                 (v.get("reasoning") or "")[:1000], weights.get(aid, {}).get("weight", CRED_START)])

    async def _grade_votes(self, trade_id: int, won: bool) -> None:
        """A vote is correct if it approved a winner or opposed a loser."""
        for v in await self.db.fetch(
                "SELECT id, approval, abstained FROM votes WHERE trade_id=?", [trade_id]):
            if v["abstained"]:
                continue
            correct = bool(v["approval"]) == won
            await self.db.execute("UPDATE votes SET correct=? WHERE id=?",
                                  [1 if correct else 0, v["id"]])

    async def credibility(self) -> Dict[str, Dict[str, Any]]:
        await self.init()
        return {r["agent_id"]: r for r in await self.db.fetch("SELECT * FROM agent_credibility")}

    async def ensure_agents(self, agent_ids: Iterable[str]) -> None:
        await self.init()
        now = time.time()
        for aid in agent_ids:
            await self.db.execute(
                """INSERT INTO agent_credibility (agent_id, weight, correct_calls, wrong_calls, updated_at)
                   VALUES (?,?,0,0,?) ON CONFLICT (agent_id) DO NOTHING""",
                [aid, CRED_START, now])

    async def update_credibility_for_trade(self, trade_id: int, *, base_rate: float = 0.08,
                                           pnl_ratio: Optional[float] = None) -> Dict[str, float]:
        """
        Multiplicative-weights update for every non-abstaining voter on a closed
        trade: w ← clamp(w · e^(±η)), η = base_rate · (0.5 + confidence/100) ·
        size_factor. Confident wrong calls cost the most. Returns new weights.
        """
        await self.init()
        size = 1.0 if pnl_ratio is None else min(2.0, 0.5 + abs(pnl_ratio))
        new: Dict[str, float] = {}
        votes = await self.db.fetch(
            "SELECT agent_id, confidence, correct FROM votes WHERE trade_id=? AND correct IS NOT NULL",
            [trade_id])
        await self.ensure_agents(v["agent_id"] for v in votes)
        cur = await self.credibility()
        now = time.time()
        for v in votes:
            aid = v["agent_id"]
            w = float(cur.get(aid, {}).get("weight", CRED_START))
            eta = base_rate * (0.5 + float(v["confidence"] or 0) / 100.0) * size
            w2 = min(CRED_MAX, max(CRED_MIN, w * math.exp(eta if v["correct"] else -eta)))
            col = "correct_calls" if v["correct"] else "wrong_calls"
            await self.db.execute(
                f"UPDATE agent_credibility SET weight=?, {col}={col}+1, updated_at=? WHERE agent_id=?",
                [w2, now, aid])
            new[aid] = round(w2, 4)
        return new

    async def agent_scorecard(self, agent_id: str) -> Dict[str, Any]:
        """An agent's own record — for its self-awareness in the War Room."""
        await self.init()
        cred = (await self.credibility()).get(agent_id, {})
        rows = await self.db.fetch(
            "SELECT correct FROM votes WHERE agent_id=? AND correct IS NOT NULL ORDER BY id DESC LIMIT 50",
            [agent_id])
        recent = [bool(r["correct"]) for r in rows]
        return {"agent_id": agent_id, "weight": cred.get("weight", CRED_START),
                "correct_calls": cred.get("correct_calls", 0), "wrong_calls": cred.get("wrong_calls", 0),
                "recent_accuracy": round(sum(recent) / len(recent), 3) if recent else None,
                "recent_n": len(recent)}

    # ── evolution rules ──────────────────────────────────────────────────────
    async def add_rule(self, *, rule_text: str, action: str,
                       symbol: Optional[str] = None, contract_type: Optional[str] = None,
                       condition: Optional[Dict[str, Any]] = None,
                       source_trade_id: Optional[int] = None, author_agent: Optional[str] = None,
                       confidence: float = 0.5) -> int:
        if action not in ("avoid", "prefer", "raise_threshold", "note"):
            raise ValueError("action must be avoid | prefer | raise_threshold | note")
        await self.init()
        # Don't let the room spam the same lesson: bump confidence instead.
        dupes = await self.db.fetch(
            """SELECT id, confidence FROM evolution_rules WHERE active=1 AND rule_text=?
               AND COALESCE(symbol,'')=COALESCE(?,'') AND COALESCE(contract_type,'')=COALESCE(?,'')""",
            [rule_text, symbol, contract_type.upper() if contract_type else None])
        if dupes:
            rid = dupes[0]["id"]
            await self.db.execute("UPDATE evolution_rules SET confidence=? WHERE id=?",
                                  [min(0.99, float(dupes[0]["confidence"]) + 0.1), rid])
            return int(rid)
        rows = await self.db.fetch(
            """INSERT INTO evolution_rules (created_at, symbol, contract_type, rule_text, condition,
                   action, source_trade_id, author_agent, confidence)
               VALUES (?,?,?,?,?,?,?,?,?) RETURNING id""",
            [time.time(), symbol, contract_type.upper() if contract_type else None, rule_text,
             _j(condition), action, source_trade_id, author_agent, float(confidence)])
        await self.export_rules_json()
        return int(rows[0]["id"])

    async def rules_for(self, symbol: Optional[str], contract_type: Optional[str],
                        limit: int = 30) -> List[Dict[str, Any]]:
        """Active rules that apply: exact scope first, then general ones."""
        await self.init()
        rows = await self.db.fetch(
            """SELECT * FROM evolution_rules WHERE active=1
               AND (symbol IS NULL OR symbol=?) AND (contract_type IS NULL OR contract_type=?)
               ORDER BY confidence DESC, created_at DESC LIMIT ?""",
            [symbol, contract_type.upper() if contract_type else None, int(limit)])
        return [_row(r) for r in rows]

    async def active_rules(self, symbol: Optional[str], limit: int = 40) -> List[Dict[str, Any]]:
        """Every active rule for this symbol (any contract) plus the general ones."""
        await self.init()
        rows = await self.db.fetch(
            """SELECT * FROM evolution_rules WHERE active=1 AND (symbol IS NULL OR symbol=?)
               ORDER BY confidence DESC, created_at DESC LIMIT ?""", [symbol, int(limit)])
        return [_row(r) for r in rows]

    async def recent_rules(self, limit: int = 30) -> List[Dict[str, Any]]:
        await self.init()
        return [_row(r) for r in await self.db.fetch(
            "SELECT * FROM evolution_rules ORDER BY id DESC LIMIT ?", [int(limit)])]

    async def rule_feedback(self, rule_id: int, *, helped: bool) -> None:
        """Rules that keep being wrong lose confidence and retire themselves."""
        await self.init()
        rows = await self.db.fetch("SELECT confidence FROM evolution_rules WHERE id=?", [rule_id])
        if not rows:
            return
        c = float(rows[0]["confidence"]) + (0.05 if helped else -0.1)
        await self.db.execute(
            """UPDATE evolution_rules SET times_triggered=times_triggered+1,
                   times_helped=times_helped+?, confidence=?, active=? WHERE id=?""",
            [1 if helped else 0, max(0.0, min(0.99, c)), 0 if c < 0.15 else 1, rule_id])

    @staticmethod
    def rule_matches(rule: Dict[str, Any], indicators: Dict[str, Any]) -> bool:
        """Evaluate a rule's machine condition, e.g. {"all": [["entropy_200", ">", 3.25]]}."""
        cond = rule.get("condition") or {}
        clauses = cond.get("all") or []
        ops = {">": float.__gt__, ">=": float.__ge__, "<": float.__lt__, "<=": float.__le__}
        for key, op, val in clauses:
            v = indicators.get(key)
            if v is None or op not in ops or not ops[op](float(v), float(val)):
                return False
        return True

    async def export_rules_json(self, path: Optional[Path] = None) -> Path:
        await self.init()
        path = path or self.rules_json_path
        rows = [_row(r) for r in await self.db.fetch(
            "SELECT * FROM evolution_rules ORDER BY id")]
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps({"exported_at": time.time(), "rules": rows}, indent=2, default=str))
        os.replace(tmp, path)
        return path

    async def import_rules_json(self, path: Optional[Path] = None) -> int:
        path = path or self.rules_json_path
        data = json.loads(path.read_text())
        n = 0
        for r in data.get("rules", []):
            await self.add_rule(rule_text=r["rule_text"], action=r["action"],
                                symbol=r.get("symbol"), contract_type=r.get("contract_type"),
                                condition=r.get("condition"), source_trade_id=r.get("source_trade_id"),
                                author_agent=r.get("author_agent"),
                                confidence=float(r.get("confidence", 0.5)))
            n += 1
        return n


def _summary(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    closed = [r for r in rows if r.get("win") is not None]
    n = len(closed)
    wins = sum(1 for r in closed if r["win"])
    pnl = sum(float(r.get("profit") or 0) for r in closed)
    staked = sum(float(r.get("stake") or 0) for r in closed)
    return {"trades": n, "wins": wins, "losses": n - wins,
            "win_rate": round(wins / n, 4) if n else None,
            "pnl": round(pnl, 2), "roi": round(pnl / staked, 4) if staked else None}
