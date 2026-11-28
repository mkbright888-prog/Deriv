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

    s = text.strip()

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

            model = cfg.model(model_key)
            try:
                started = time.perf_counter()
                text, usage, attempts = await self._call_provider(
                    cfg, model, system, user,
                    temperature=temperature, max_tokens=max_tokens,
                )
                total_attempts += attempts
                data = extract_json(text)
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
                health.record_failure(cfg, str(exc))
                errors.append(str(exc))
                log.warning("route %s: %s — falling back", task.value, exc)
                continue
            except ValueError as exc:  # JSON extraction failed
                health.record_failure(cfg, f"bad JSON: {exc}")
                errors.append(f"{provider.value}: unparseable response ({exc})")
                log.warning("route %s: %s/%s returned non-JSON — falling back",
                            task.value, provider.value, model)
                continue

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
            "max_tokens": max_tokens,
            "response_format": {"type": "json_object"},   # JSON mode
            "stream": False,
        }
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
