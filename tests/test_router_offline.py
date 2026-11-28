"""
tests.test_router_offline
─────────────────────────
Simulates providers retiring models (HTTP 404/410) with a mock HTTP transport and
checks the router self-heals: it lists the provider's current models, picks a
suitable replacement, drops JSON mode for models that reject it, and strips
<think> blocks from reasoning models. No network, no keys.

Run:  python -m tests.test_router_offline
"""
from __future__ import annotations

import asyncio
import json

import httpx

from config import Provider, TaskClass, settings
from core.llm_router import LLMRouter, _pick_model, extract_json

GOOD = json.dumps({"agent_id": "x", "approval": True, "confidence": 77,
                   "recommended_asset": "R_75", "recommended_contract": "CALL",
                   "reasoning": "ok"})


def check(name, cond, detail=""):
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f" — {detail}" if detail else ""))
    assert cond, f"{name}: {detail}"


def _handler(calls):
    def handle(req: httpx.Request) -> httpx.Response:
        url = str(req.url)
        calls.append(url)
        if url.endswith("/models"):
            if "groq" in url:
                return httpx.Response(200, json={"data": [
                    {"id": "whisper-large-v3"}, {"id": "openai/gpt-oss-20b"},
                    {"id": "meta-llama/llama-4-scout-17b-16e-instruct"},
                    {"id": "moonshotai/kimi-k2-instruct"}]})
            # Nvidia still *lists* two models that will 404/410 when called.
            return httpx.Response(200, json={"data": [
                {"id": "nvidia/nv-embedqa-e5-v5"}, {"id": "qwen/qwen3-235b-a22b"},
                {"id": "meta/llama-4-maverick-17b-128e-instruct"},
                {"id": "nvidia/llama-3.1-nemotron-70b-instruct"},
                {"id": "meta/llama-3.3-70b-instruct"}]})
        body = json.loads(req.content)
        model = body["model"]
        if model in ("llama-3.3-70b-versatile", "meta-llama/llama-4-maverick-17b-128e-instruct",
                     "meta/llama-4-maverick-17b-128e-instruct"):
            return httpx.Response(404, json={"error": {"code": "model_not_found"}})
        if model == "nvidia/llama-3.1-nemotron-70b-instruct":
            return httpx.Response(410, json={"title": "Gone"})
        if model == "qwen/qwen3-235b-a22b" and "response_format" in body:
            return httpx.Response(400, json={"error": "response_format not supported"})
        content = GOOD
        if model == "qwen/qwen3-235b-a22b":
            content = "<think>let me think {not json}</think>" + GOOD
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})
    return handle


async def _run():
    # Enable groq + nvidia with dummy keys and force stale configured models.
    prov = dict(settings.providers)
    from dataclasses import replace
    prov[Provider.GROQ] = replace(prov[Provider.GROQ], api_key="gsk_test",
                                  models={"fast": "llama-3.3-70b-versatile",
                                          "main": "llama-3.3-70b-versatile"})
    prov[Provider.NVIDIA] = replace(prov[Provider.NVIDIA], api_key="nvapi-test",
                                    models={"heavy": "meta/llama-4-maverick-17b-128e-instruct",
                                            "nemotron": "nvidia/llama-3.1-nemotron-70b-instruct"})
    prov[Provider.GEMINI] = replace(prov[Provider.GEMINI], api_key="")
    original = settings.providers
    object.__setattr__(settings, "providers", prov)
    try:
        calls = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(_handler(calls)))
        router = LLMRouter(http_client=client)

        print("== retired models self-heal ==")
        r = await router.route_json_full(TaskClass.FAST_MICRO, "sys", "user")
        check("fast task answered despite retired model", r.data["approval"] is True,
              f"via {r.provider.value}/{r.model}")
        check("picked a real chat model (not whisper)", "whisper" not in r.model, r.model)

        r = await router.route_json_full(TaskClass.HEAVY_REASON, "sys", "user")
        check("heavy task answered after 404 → replacement", r.data["confidence"] == 77,
              f"via {r.provider.value}/{r.model}")
        check("never picked an embedding model", "embed" not in r.model, r.model)

        r = await router.route_json_full(TaskClass.LARGE_CONTEXT, "sys", "user")
        check("large-context task answered after 410 Gone", r.data["approval"] is True,
              f"via {r.provider.value}/{r.model}")
        check("listed-but-retired models caught via 404/410", len(router._bad_models) >= 1,
              str(sorted(m for _, m in router._bad_models)))
        check("failures from retired models don't trip the breaker",
              not router._health[Provider.NVIDIA].in_cooldown())
        print("  models in use:", router.models_in_use())

        print("\n== reasoning models / json mode ==")
        check("<think> block stripped before JSON parse",
              extract_json("<think>{a}</think>" + GOOD)["confidence"] == 77)
        bad = set()
        pick = _pick_model(Provider.NVIDIA, "heavy",
                           ["nvidia/nv-embedqa-e5-v5", "qwen/qwen3-235b-a22b"], bad)
        check("pick prefers chat family over embeddings", pick == "qwen/qwen3-235b-a22b", pick)
        # Force a json-mode rejection path
        router._resolved[(Provider.NVIDIA, "heavy")] = "qwen/qwen3-235b-a22b"
        r = await router.route_json_full(TaskClass.HEAVY_REASON, "sys", "user")
        check("model rejecting JSON mode retried without it",
              (Provider.NVIDIA, "qwen/qwen3-235b-a22b") in router._no_json_mode
              and r.data["approval"] is True, r.model)
        await client.aclose()
    finally:
        object.__setattr__(settings, "providers", original)
    print("\n✅ ROUTER SELF-HEALING TEST PASSED")


def test_router_offline():
    asyncio.run(_run())


if __name__ == "__main__":
    asyncio.run(_run())
