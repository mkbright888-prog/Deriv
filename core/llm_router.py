"""
core.llm_router
───────────────
A single async client that routes JSON-mode LLM calls across three providers:

    • Groq        (OpenAI-compatible)   — fast micro-decisions / tick analysis
    • Google Gemini (generateContent)   — large-context multi-timeframe synthesis
    • Nvidia NIM  (OpenAI-compatible)    — heavy quantitative reasoning / consensus

Features
────────
* One shared `httpx.AsyncClient` (connection pooling, HTTP/2).
* JSON-mode enforcement per provider, plus a defensive JSON extractor that
  rescues content wrapped in prose or ```json fences.
* Per-call exponential backoff with jitter on 429 / 5xx / timeouts, honouring a
  `Retry-After` header when the provider sends one.
* Automatic provider fallback: each `TaskClass` has an ordered preference chain
  (see config.LLM_ROUTING).  If the preferred provider is rate-limited, in
  cooldown, disabled, or exhausts its retries, the router transparently tries
  the next entry in the chain.
* A lightweight health circuit-breaker per provider so a dead key doesn't get
  hammered on every call.

Public surface
──────────────
    router = LLMRouter()
    decision = await router.route_json(
        task=TaskClass.FAST_MICRO,
        system="You are ...",
        user="Analyse ...",
        schema_hint=AGENT_DECISION_SCHEMA,   # optional, injected into the prompt
    )
    await router.aclose()

`route_json` always returns a parsed `dict` (never a raw string) or raises
`LLMRouterError` if every provider in the chain failed.
"""
from __future__ import annotations

import asyncio
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import httpx

from config import Provider, ProviderConfig, TaskClass, settings
from utils.logger import get_logger

log = get_logger(__name__)

import re as _re

_THINK_RE = _re.compile(r"<think>.*?</think>", _re.S | _re.I)

# Models that "think" before answering need a larger token budget.
_REASONING_HINTS = ("gpt-oss", "-r1", "reasoning", "qwen3", "magistral", "o1", "o3",
                    "thinking", "nemotron-super", "nemotron-ultra")


def _is_reasoning(model: str) -> bool:
    m = model.lower()
    return any(h in m for h in _REASONING_HINTS)


# Not chat models — never pick these.
_EXCLUDE = ("whisper", "tts", "guard", "embed", "rerank", "speech", "audio", "asr",
            "safety", "reward", "orpheus", "playai", "parse", "ocr", "clip", "cosmos",
            "image", "vila", "kosmos", "deplot", "fuyu", "paligemma", "neva",
            "retriever", "translat", "sdxl", "flux", "bge", "compound", "aqa",
            "live", "native-audio", "nemoguard", "content-safety", "pii", "vision",
            "-vl", "visual", "code-gecko", "gemma-3n")

# Preferred model families per (provider, role), best first.
_PREFS: Dict[Tuple[str, str], List[str]] = {
    ("groq", "fast"): ["llama-3.1-8b", "instant", "llama-4-scout", "gpt-oss-20b",
                       "qwen3-32b", "gemma", "gpt-oss-120b"],
    ("groq", "main"): ["llama-4-maverick", "70b", "kimi-k2", "llama-4-scout",
                       "gpt-oss-120b", "qwen3-32b", "gpt-oss-20b"],
    ("nvidia", "heavy"): ["405b", "llama-4-maverick", "deepseek-v3", "kimi-k2",
                          "qwen3-235b", "gpt-oss-120b", "nemotron-ultra", "70b",
                          "nemotron-super", "49b"],
    ("nvidia", "nemotron"): ["llama-3.3-70b", "nemotron-super", "49b", "70b",
                             "llama-4-scout", "llama-4-maverick", "gpt-oss-20b",
                             "gpt-oss-120b"],
    ("gemini", "flash"): ["flash-lite", "flash"],
    ("gemini", "pro"): ["pro", "flash"],
}


_WAIT_RE = _re.compile(r"try again in\s*(?:(\d+)h)?\s*(?:(\d+)m)?\s*(?:([\d.]+)s)?", _re.I)


def _quota_wait(status: int, body: str) -> Optional[float]:
    """Seconds until a spent daily/hourly quota resets, or None if it isn't one."""
    if status != 429:
        return None
    low = body.lower()
    if not any(x in low for x in ("per day", "tokens per day", "requests per day", "(tpd)",
                                  "(rpd)", "daily", "quota exceeded", "resource_exhausted")):
        return None
    m = _WAIT_RE.search(body)
    if m and any(m.groups()):
        h, mi, se = m.groups()
        return int(h or 0) * 3600 + int(mi or 0) * 60 + float(se or 0) + 30
    return 3600.0


def _pick_model(provider, key: str, available: List[str], bad: set) -> Optional[str]:
    pv = provider.value if hasattr(provider, "value") else str(provider)
    usable = [m for m in available
              if (provider, m) not in bad
              and not any(x in m.lower() for x in _EXCLUDE)]
    if not usable:
        return None

    def rank(m: str):
        low = m.lower()
        unstable = any(x in low for x in ("preview", "exp", "-beta", "alpha"))
        return (unstable, [-ord(c) for c in low])   # stable first, then newest-ish

    for kw in _PREFS.get((pv, key), []):
        hits = [m for m in usable if kw in m.lower()]
        if hits:
            return sorted(hits, key=rank)[0]
    return sorted(usable, key=rank)[0]


# ══════════════════════════════════════════════════════════════════════════════
#  Errors
# ══════════════════════════════════════════════════════════════════════════════
class LLMRouterError(RuntimeError):
    """Raised when every provider in a routing chain fails."""


class ProviderCallError(RuntimeError):
    """Internal: a single provider call failed (after its own retries)."""

    def __init__(self, provider: Provider, message: str, *, retryable: bool) -> None:
        super().__init__(f"[{provider.value}] {message}")
        self.provider = provider
        self.retryable = retryable


# ══════════════════════════════════════════════════════════════════════════════
#  Result container
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class LLMResult:
    """What `route_json` returns under the hood (also exposed for telemetry)."""
    data: Dict[str, Any]
    provider: Provider
    model: str
    latency_ms: float
    attempts: int
    raw_text: str = ""
    usage: Dict[str, Any] = field(default_factory=dict)


# ══════════════════════════════════════════════════════════════════════════════
#  Health circuit-breaker state (per provider)
# ══════════════════════════════════════════════════════════════════════════════
@dataclass
class _ProviderHealth:
    consecutive_failures: int = 0
    cooldown_until: float = 0.0            # monotonic timestamp
    total_calls: int = 0
    total_failures: int = 0
    last_error: str = ""

    def in_cooldown(self) -> bool:
        return time.monotonic() < self.cooldown_until

    def record_success(self) -> None:
        self.consecutive_failures = 0
        self.total_calls += 1

    def record_failure(self, cfg: ProviderConfig, err: str) -> None:
        self.consecutive_failures += 1
        self.total_calls += 1
        self.total_failures += 1
        self.last_error = err
        if self.consecutive_failures >= cfg.failure_threshold:
            self.cooldown_until = time.monotonic() + cfg.cooldown_s
            log.warning(
                "Provider %s tripped circuit-breaker (%d consecutive failures) — "
                "cooling down %.0fs",
                cfg.name.value, self.consecutive_failures, cfg.cooldown_s,
            )


# ══════════════════════════════════════════════════════════════════════════════
#  JSON extraction helper
# ══════════════════════════════════════════════════════════════════════════════
def extract_json(text: str) -> Dict[str, Any]:
    """
    Best-effort parse of an LLM response into a JSON object.

    Handles:
      * clean JSON
      * ```json ... ``` fenced blocks
      * leading/trailing prose around a single {...} object
    Raises ValueError if nothing parseable is found.
    """
    if not text or not text.strip():
        raise ValueError("empty response")

    s = _THINK_RE.sub("", text).strip()

    # 1) straight parse
    try:
        obj = json.loads(s)
        if isinstance(obj, dict):
            return obj
        if isinstance(obj, list) and obj and isinstance(obj[0], dict):
            return obj[0]
    except json.JSONDecodeError:
        pass

    # 2) strip code fences
    if "```" in s:
        parts = s.split("```")
        for chunk in parts:
            chunk = chunk.strip()
            if chunk.lower().startswith("json"):
                chunk = chunk[4:].strip()
            try:
                obj = json.loads(chunk)
                if isinstance(obj, dict):
                    return obj
            except json.JSONDecodeError:
                continue

    # 3) slice the outermost balanced {...}
    start = s.find("{")
    end = s.rfind("}")
    if start != -1 and end != -1 and end > start:
        candidate = s[start : end + 1]
        try:
            obj = json.loads(candidate)
            if isinstance(obj, dict):
                return obj
        except json.JSONDecodeError:
            pass

    raise ValueError(f"no JSON object found in response: {text[:200]!r}")


# ══════════════════════════════════════════════════════════════════════════════
#  The router
# ══════════════════════════════════════════════════════════════════════════════
class LLMRouter:
    def __init__(self, http_client: Optional[httpx.AsyncClient] = None) -> None:
        self._client = http_client or httpx.AsyncClient(
            timeout=httpx.Timeout(90.0, connect=10.0),
            limits=httpx.Limits(max_connections=50, max_keepalive_connections=20),
            trust_env=True,                      # pick up proxy + CA bundle from env
            headers={"User-Agent": "deriv-swarm/1.0"},
        )
        self._owns_client = http_client is None
        self._health: Dict[Provider, _ProviderHealth] = {
            p: _ProviderHealth() for p in Provider
        }
        # Model auto-discovery: providers retire models often, so instead of
        # trusting hardcoded names we ask each provider what it serves today.
        self._models: Dict[Provider, Tuple[float, List[str]]] = {}
        self._resolved: Dict[Tuple[Provider, str], str] = {}
        self._bad_models: set = set()          # (provider, model) that 404/410'd
        self._no_json_mode: set = set()        # (provider, model) rejecting json mode
        self._json_strikes: Dict[Tuple[Provider, str], int] = {}  # consecutive non-JSON
        # Temporarily benched models (daily quota spent, too slow, garbled JSON):
        # (provider, model) → unix time when it may be tried again.
        self._benched: Dict[Tuple[Provider, str], float] = {}
        self._model_lock = asyncio.Lock()

    # ── lifecycle ────────────────────────────────────────────────────────────
    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def __aenter__(self) -> "LLMRouter":
        return self

    async def __aexit__(self, *_exc) -> None:
        await self.aclose()

    # ── public API ───────────────────────────────────────────────────────────
    async def route_json(
        self,
        task: TaskClass,
        system: str,
        user: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        override_chain: Optional[List[Tuple[Provider, str]]] = None,
    ) -> Dict[str, Any]:
        """
        Run the prompt through the preferred provider for `task`, falling back
        down the chain on failure.  Returns the parsed JSON dict.
        """
        result = await self.route_json_full(
            task, system, user,
            schema_hint=schema_hint,
            temperature=temperature,
            max_tokens=max_tokens,
            override_chain=override_chain,
        )
        return result.data

    def _unusable(self) -> set:
        now = time.time()
        return set(self._bad_models) | {k for k, t in self._benched.items() if t > now}

    def _bench(self, provider: Provider, model: str, model_key: str, seconds: float,
               why: str) -> None:
        self._benched[(provider, model)] = time.time() + max(60.0, seconds)
        self._resolved.pop((provider, model_key), None)
        log.warning("%s/%s benched for %.0f min (%s) — switching to another model.",
                    provider.value, model, max(60.0, seconds) / 60, why)

    async def route_json_full(
        self,
        task: TaskClass,
        system: str,
        user: str,
        *,
        schema_hint: Optional[Dict[str, Any]] = None,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        override_chain: Optional[List[Tuple[Provider, str]]] = None,
    ) -> LLMResult:
        """Same as route_json but returns the full LLMResult (provider, latency…)."""
        chain = override_chain or settings.routing.get(task, [])
        if not chain:
            raise LLMRouterError(f"no routing chain configured for task {task}")

        if schema_hint:
            user = self._inject_schema(user, schema_hint)

        errors: List[str] = []
        total_attempts = 0

        for provider, model_key in chain:
            cfg = settings.provider(provider)
            health = self._health[provider]

            if not cfg.enabled:
                errors.append(f"{provider.value}: disabled (no API key)")
                continue
            if health.in_cooldown():
                errors.append(f"{provider.value}: in cooldown")
                continue

            # Up to 3 tries on this provider: a retired model or a model that
            # rejects JSON mode is self-healing (pick another / drop json mode).
            tried: set = set()
            for _ in range(4):
                model = await self._model_for(cfg, model_key)
                if model in tried:               # nothing new left on this provider
                    errors.append(f"{provider.value}: every usable model is benched")
                    break
                tried.add(model)
                try:
                    started = time.perf_counter()
                    text, usage, attempts = await self._call_provider(
                        cfg, model, system, user,
                        temperature=temperature, max_tokens=max_tokens,
                    )
                    total_attempts += attempts
                    data = extract_json(text)
                    self._json_strikes.pop((provider, model), None)
                    health.record_success()
                    latency_ms = (time.perf_counter() - started) * 1000.0
                    log.debug(
                        "route %s → %s/%s ok (%.0fms, %d attempts)",
                        task.value, provider.value, model, latency_ms, attempts,
                    )
                    return LLMResult(
                        data=data, provider=provider, model=model,
                        latency_ms=latency_ms, attempts=total_attempts,
                        raw_text=text, usage=usage,
                    )
                except ProviderCallError as exc:
                    if getattr(exc, "model_gone", False):
                        self._bad_models.add((provider, model))
                        self._resolved.pop((provider, model_key), None)
                        log.warning("Model %s is no longer served by %s — "
                                    "switching to another model.", model, provider.value)
                        continue
                    if getattr(exc, "quota_wait", None) is not None:
                        self._bench(provider, model, model_key, exc.quota_wait,
                                    "daily quota used up")
                        errors.append(f"{provider.value}/{model}: daily quota used up")
                        continue
                    if getattr(exc, "slow_model", False):
                        self._bench(provider, model, model_key, 1800, "timed out twice")
                        errors.append(f"{provider.value}/{model}: too slow")
                        continue
                    if (getattr(exc, "json_mode_unsupported", False)
                            and (provider, model) not in self._no_json_mode):
                        self._no_json_mode.add((provider, model))
                        log.info("%s/%s rejects JSON mode — retrying without it.",
                                 provider.value, model)
                        continue
                    health.record_failure(cfg, str(exc))
                    errors.append(str(exc))
                    log.warning("route %s: %s — falling back", task.value, exc)
                    break
                except ValueError as exc:  # JSON extraction failed
                    strikes = self._json_strikes.get((provider, model), 0) + 1
                    self._json_strikes[(provider, model)] = strikes
                    if strikes == 1:
                        self._bench(provider, model, model_key, 3600, "returned non-JSON")
                        errors.append(f"{provider.value}/{model}: non-JSON")
                        continue
                    if strikes >= 2:
                        # This model can't follow the JSON format — set it aside
                        # and let discovery pick a different one.
                        self._bad_models.add((provider, model))
                        self._resolved.pop((provider, model_key), None)
                        log.warning("%s/%s keeps returning non-JSON — switching to "
                                    "another model.", provider.value, model)
                        continue
                    health.record_failure(cfg, f"bad JSON: {exc}")
                    errors.append(f"{provider.value}: unparseable response ({exc})")
                    log.warning("route %s: %s/%s returned non-JSON — falling back",
                                task.value, provider.value, model)
                    break
            else:
                errors.append(f"{provider.value}: no working model found")

        raise LLMRouterError(
            f"all providers failed for task {task.value}: " + " | ".join(errors)
        )

    # ── per-provider call with internal retry/backoff ────────────────────────
    async def _call_provider(
        self,
        cfg: ProviderConfig,
        model: str,
        system: str,
        user: str,
        *,
        temperature: float,
        max_tokens: int,
    ) -> Tuple[str, Dict[str, Any], int]:
        """
        Call one provider, retrying transient errors with exponential backoff.
        Returns (raw_text, usage_dict, attempts_made).
        Raises ProviderCallError when retries are exhausted or the error is fatal.
        """
        attempt = 0
        timeouts = 0
        last_exc: Optional[Exception] = None

        while attempt < cfg.max_retries:
            attempt += 1
            try:
                if cfg.kind == "openai":
                    return (*(await self._call_openai_compatible(
                        cfg, model, system, user, temperature, max_tokens)), attempt)
                elif cfg.kind == "gemini":
                    return (*(await self._call_gemini(
                        cfg, model, system, user, temperature, max_tokens)), attempt)
                else:
                    raise ProviderCallError(cfg.name, f"unknown kind {cfg.kind}", retryable=False)

            except ProviderCallError as exc:
                last_exc = exc
                if not exc.retryable:
                    raise
                if "timeout" in str(exc).lower():
                    timeouts += 1
                    if timeouts >= 2:          # a slow model rarely gets faster
                        e2 = ProviderCallError(cfg.name, f"timed out twice ({exc})",
                                               retryable=True)
                        e2.slow_model = True    # type: ignore[attr-defined]
                        raise e2
                delay = self._backoff_delay(cfg, attempt, getattr(exc, "retry_after", None))
                log.debug("%s attempt %d/%d failed (%s); retry in %.2fs",
                          cfg.name.value, attempt, cfg.max_retries, exc, delay)
                await asyncio.sleep(delay)

            except (httpx.TimeoutException, httpx.TransportError) as exc:
                last_exc = exc
                delay = self._backoff_delay(cfg, attempt, None)
                log.debug("%s attempt %d/%d transport error (%s); retry in %.2fs",
                          cfg.name.value, attempt, cfg.max_retries, exc, delay)
                await asyncio.sleep(delay)

        raise ProviderCallError(
            cfg.name, f"exhausted {cfg.max_retries} retries (last: {last_exc})",
            retryable=True,
        )

    def _backoff_delay(self, cfg: ProviderConfig, attempt: int,
                       retry_after: Optional[float]) -> float:
        if retry_after is not None:
            return min(retry_after, cfg.backoff_max_s)
        base = min(cfg.backoff_base_s * (2 ** (attempt - 1)), cfg.backoff_max_s)
        return base + random.uniform(0, base * 0.25)   # full-ish jitter

    # ── OpenAI-compatible providers (Groq, Nvidia NIM) ───────────────────────
    async def _call_openai_compatible(
        self, cfg: ProviderConfig, model: str, system: str, user: str,
        temperature: float, max_tokens: int,
    ) -> Tuple[str, Dict[str, Any]]:
        url = f"{cfg.base_url}/chat/completions"
        payload = {
            "model": model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "temperature": temperature,
            # Generous cap: answers are short JSON, but models that "think" first
            # (some unlisted) return nothing if the cap cuts them off.
            "max_tokens": max(max_tokens, 4096 if _is_reasoning(model) else 2048),
            "stream": False,
        }
        if (cfg.name, model) not in self._no_json_mode:
            payload["response_format"] = {"type": "json_object"}   # JSON mode
        headers = {
            "Authorization": f"Bearer {cfg.api_key}",
            "Content-Type": "application/json",
        }
        resp = await self._post(cfg, url, payload, headers)
        body = self._json_body(cfg, resp)

        try:
            choice = body["choices"][0]
            text = choice["message"]["content"] or ""
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderCallError(cfg.name, f"malformed response: {exc}", retryable=False)

        usage = body.get("usage", {}) or {}
        return text, usage

    # ── Gemini (generateContent) ─────────────────────────────────────────────
    async def _call_gemini(
        self, cfg: ProviderConfig, model: str, system: str, user: str,
        temperature: float, max_tokens: int,
    ) -> Tuple[str, Dict[str, Any]]:
        url = f"{cfg.base_url}/models/{model}:generateContent"
        payload = {
            "system_instruction": {"parts": [{"text": system}]},
            "contents": [{"role": "user", "parts": [{"text": user}]}],
            "generationConfig": {
                "temperature": temperature,
                "maxOutputTokens": max_tokens,
                "response_mime_type": "application/json",   # Gemini JSON mode
            },
        }
        # Gemini takes the key as a query param (x-goog-api-key header also works).
        headers = {"Content-Type": "application/json", "x-goog-api-key": cfg.api_key}
        resp = await self._post(cfg, url, payload, headers)
        body = self._json_body(cfg, resp)

        try:
            candidates = body.get("candidates") or []
            if not candidates:
                # promptFeedback may explain a safety block
                fb = body.get("promptFeedback", {})
                raise ProviderCallError(
                    cfg.name, f"no candidates (feedback={fb})", retryable=False)
            parts = candidates[0]["content"]["parts"]
            text = "".join(p.get("text", "") for p in parts)
        except (KeyError, IndexError, TypeError) as exc:
            raise ProviderCallError(cfg.name, f"malformed response: {exc}", retryable=False)

        usage = body.get("usageMetadata", {}) or {}
        return text, usage

    # ── HTTP plumbing shared by all providers ────────────────────────────────
    async def _post(self, cfg: ProviderConfig, url: str,
                    payload: Dict[str, Any], headers: Dict[str, str]) -> httpx.Response:
        try:
            resp = await self._client.post(
                url, json=payload, headers=headers, timeout=cfg.timeout_s)
        except httpx.TimeoutException as exc:
            raise ProviderCallError(cfg.name, f"timeout: {exc}", retryable=True)
        except httpx.TransportError as exc:
            raise ProviderCallError(cfg.name, f"transport: {exc}", retryable=True)

        if resp.status_code == 200:
            return resp

        # Classify the failure.
        retryable = resp.status_code == 429 or 500 <= resp.status_code < 600
        snippet = resp.text[:300].replace("\n", " ")
        err = ProviderCallError(
            cfg.name, f"HTTP {resp.status_code}: {snippet}", retryable=retryable)
        low = snippet.lower()
        # The endpoint URL is fixed and correct, so a 404/410 from it means the
        # *model* is gone (retired / not on this account).
        quota = _quota_wait(resp.status_code, resp.text)
        if quota is not None:
            # A per-day (or per-hour) allowance is spent: retrying this model is
            # pointless until it resets — another model on the account has its own.
            err.retryable = False                       # type: ignore[attr-defined]
            err.quota_wait = quota                      # type: ignore[attr-defined]
        elif resp.status_code in (404, 410):
            err.model_gone = True                       # type: ignore[attr-defined]
        elif resp.status_code == 400 and ("response_format" in low
                                          or "json_object" in low or "json mode" in low):
            err.json_mode_unsupported = True            # type: ignore[attr-defined]
        # Attach Retry-After for smarter backoff.
        ra = resp.headers.get("retry-after")
        if ra:
            try:
                err.retry_after = float(ra)   # type: ignore[attr-defined]
            except ValueError:
                pass
        raise err

    def _json_body(self, cfg: ProviderConfig, resp: httpx.Response) -> Dict[str, Any]:
        try:
            return resp.json()
        except json.JSONDecodeError as exc:
            raise ProviderCallError(
                cfg.name, f"non-JSON HTTP body: {exc}", retryable=False)

    # ── model auto-discovery ─────────────────────────────────────────────────
    async def _list_models(self, cfg: ProviderConfig) -> List[str]:
        """Model ids this provider currently serves (cached 6 h)."""
        cached = self._models.get(cfg.name)
        if cached and time.time() - cached[0] < 6 * 3600:
            return cached[1]
        ids: List[str] = []
        try:
            if cfg.kind == "openai":
                r = await self._client.get(
                    f"{cfg.base_url}/models", timeout=20.0,
                    headers={"Authorization": f"Bearer {cfg.api_key}"})
                r.raise_for_status()
                for m in r.json().get("data", []):
                    if m.get("active", True) is not False and m.get("id"):
                        ids.append(m["id"])
            elif cfg.kind == "gemini":
                r = await self._client.get(
                    f"{cfg.base_url}/models", params={"pageSize": 1000}, timeout=20.0,
                    headers={"x-goog-api-key": cfg.api_key})
                r.raise_for_status()
                for m in r.json().get("models", []):
                    if "generateContent" in (m.get("supportedGenerationMethods") or []):
                        ids.append(str(m.get("name", "")).removeprefix("models/"))
        except Exception as exc:  # noqa: BLE001
            log.warning("Could not list %s models (%s) — using configured names.",
                        cfg.name.value, exc)
            return []
        self._models[cfg.name] = (time.time(), ids)
        log.info("%s serves %d models.", cfg.name.value, len(ids))
        return ids

    async def _model_for(self, cfg: ProviderConfig, key: str) -> str:
        """The configured model if still served, else the best available match."""
        bad = self._unusable()
        cached = self._resolved.get((cfg.name, key))
        if cached and (cfg.name, cached) not in bad:
            return cached
        async with self._model_lock:
            bad = self._unusable()
            cached = self._resolved.get((cfg.name, key))
            if cached and (cfg.name, cached) not in bad:
                return cached
            configured = cfg.model(key)
            available = await self._list_models(cfg)
            if (not available or configured in available) and \
                    (cfg.name, configured) not in bad:
                choice = configured
            else:
                choice = _pick_model(cfg.name, key, available, bad) \
                    or configured
                if choice != configured:
                    log.warning("%s: '%s' unavailable — using '%s' for %s tasks.",
                                cfg.name.value, configured, choice, key)
            self._resolved[(cfg.name, key)] = choice
            return choice

    def models_in_use(self) -> Dict[str, str]:
        return {f"{p.value}:{k}": m for (p, k), m in self._resolved.items()}

    # ── telemetry ────────────────────────────────────────────────────────────
    def health_snapshot(self) -> Dict[str, Dict[str, Any]]:
        """For the Agent 18 latency/health monitor and the CLI dashboard."""
        out: Dict[str, Dict[str, Any]] = {}
        for prov, h in self._health.items():
            cfg = settings.provider(prov)
            out[prov.value] = {
                "enabled": cfg.enabled,
                "in_cooldown": h.in_cooldown(),
                "consecutive_failures": h.consecutive_failures,
                "total_calls": h.total_calls,
                "total_failures": h.total_failures,
                "last_error": h.last_error,
                "models": sorted({m for (pp, _k), m in self._resolved.items()
                                  if pp == prov}),
            }
        return out

    # ── prompt helpers ───────────────────────────────────────────────────────
    @staticmethod
    def _inject_schema(user: str, schema: Dict[str, Any]) -> str:
        return (
            f"{user}\n\n"
            "Respond with a SINGLE valid JSON object and nothing else. "
            "It MUST match this schema exactly:\n"
            f"{json.dumps(schema, indent=2)}"
        )


# ──────────────────────────────────────────────────────────────────────────────
#  Manual smoke test:  python -m core.llm_router
#  (requires at least one real API key in .env)
# ──────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    async def _demo() -> None:
        schema = {
            "agent_id": "string",
            "approval": "boolean",
            "confidence": "number 0-100",
            "recommended_asset": "string",
            "recommended_contract": "string",
            "reasoning": "string",
        }
        async with LLMRouter() as router:
            issues = settings.validate(require_llm=True)
            if issues:
                print("Config issues:", issues)
                return
            try:
                out = await router.route_json(
                    task=TaskClass.FAST_MICRO,
                    system=("You are a Deriv market scanner agent. "
                            "Return ONLY the JSON decision."),
                    user=("Volatility 75 Index is trending up with rising tick "
                          "velocity. Should we approve a Rise contract?"),
                    schema_hint=schema,
                )
                print("Decision:", json.dumps(out, indent=2))
                print("Health:", json.dumps(router.health_snapshot(), indent=2))
            except LLMRouterError as exc:
                print("Router failed:", exc)

    asyncio.run(_demo())
