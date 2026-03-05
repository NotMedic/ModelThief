"""
llama_proxy.py — OpenAI-compatible reverse proxy over discovered llama.cpp servers.

Loads llama_cpp_models_results.json, groups servers by model family + parameter count,
and round-robins requests across healthy backends for each group.

Run:
    python llama_proxy.py [--port 8080] [--results llama_cpp_models_results.json]

Usage (OpenAI client):
    from openai import OpenAI
    client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")
    resp = client.chat.completions.create(model="Kimi-K2.5 (1026B)", messages=[...])
"""

import argparse
import json
import logging
import re
import time
import itertools
import asyncio
from collections import defaultdict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse, StreamingResponse

# ---------------------------------------------------------------------------
# Logging
# ---------------------------------------------------------------------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("llama_proxy")

# ---------------------------------------------------------------------------
# Model-name normalisation
# ---------------------------------------------------------------------------
# Strip quantisation suffixes and shard identifiers so that e.g.
#  "Kimi-K2.5-Q4_K_M-00001-of-00013.gguf" → "Kimi-K2.5"
#  "DeepSeek-V3.2-UD-IQ1_M-00001-of-00005.gguf" → "DeepSeek-V3.2"
#  "unsloth/Kimi-K2.5" → "Kimi-K2.5"
_QUANT_RE = re.compile(
    r"[-_](?:UD[-_])?(?:Q\d|IQ\d|BF16|F16|MXFP4|Q8|Q4|Q3|Q2|Q6)[^\s]*",
    re.IGNORECASE,
)
_SHARD_RE = re.compile(r"-\d{5}-of-\d{5}", re.IGNORECASE)
_EXT_RE   = re.compile(r"\.gguf$", re.IGNORECASE)
_PATH_RE  = re.compile(r"^.*[/\\]")  # strip leading path components


def normalise_name(raw: str) -> str:
    name = raw.strip()
    name = _PATH_RE.sub("", name)          # strip path prefix
    if "/" in name:                        # handle "unsloth/Kimi-K2.5"
        name = name.split("/", 1)[-1]
    name = _EXT_RE.sub("", name)
    name = _SHARD_RE.sub("", name)
    name = _QUANT_RE.sub("", name)
    name = name.strip("-_ ")
    return name or raw.strip()


def fmt_params(n: int | None) -> str:
    if n is None:
        return "?"
    if n >= 1_000_000_000:
        return f"{n/1_000_000_000:.0f}B"
    if n >= 1_000_000:
        return f"{n/1_000_000:.0f}M"
    return str(n)


# ---------------------------------------------------------------------------
# Load & group backends
# ---------------------------------------------------------------------------

def load_backends(results_path: Path) -> dict[str, dict]:
    """
    Returns a dict keyed by "<NormalisedName> (<Params>)" (the "model id"
    exposed to callers).  Each value is:
        {
          "model_id":   str,
          "n_params":   int | None,
          "n_ctx_train": int | None,
          "backends":   [ {"url": str, "org": str, "country": str}, ... ],
          "_cycle":     itertools.cycle  (over backends list)
        }
    """
    data = json.loads(results_path.read_text())
    groups: dict[str, dict] = {}

    for result in data.get("results", []):
        if result.get("dead"):
            continue
        models_blob = result.get("models")
        if not models_blob or not isinstance(models_blob, dict):
            continue
        backend_info = {
            "url":     result["url"],
            "org":     result.get("org", ""),
            "country": (result.get("location") or {}).get("country_name", ""),
        }
        for entry in models_blob.get("data", []):
            meta   = entry.get("meta", {})
            raw_id = entry.get("id", "")
            name   = normalise_name(raw_id)
            params = meta.get("n_params")
            ctx    = meta.get("n_ctx_train")
            key    = f"{name} ({fmt_params(params)})"

            if key not in groups:
                groups[key] = {
                    "model_id":    key,
                    "n_params":    params,
                    "n_ctx_train": ctx,
                    "backends":    [],
                }
            # avoid duplicate URLs in same group
            urls = {b["url"] for b in groups[key]["backends"]}
            if backend_info["url"] not in urls:
                groups[key]["backends"].append(dict(backend_info))

    # attach round-robin cycles
    for g in groups.values():
        g["_cycle"] = itertools.cycle(g["backends"])

    log.info("Loaded %d model groups from %s", len(groups), results_path)
    return groups


# ---------------------------------------------------------------------------
# App setup
# ---------------------------------------------------------------------------

@asynccontextmanager
async def _lifespan(app: FastAPI):
    global _http_client
    limits = httpx.Limits(max_connections=200, max_keepalive_connections=40)
    _http_client = httpx.AsyncClient(limits=limits, follow_redirects=True, timeout=PROXY_TIMEOUT)
    yield
    await _http_client.aclose()


app = FastAPI(title="llama-proxy", version="0.1.0", lifespan=_lifespan)

# populated in main() before serving
GROUPS: dict[str, dict] = {}
PROXY_TIMEOUT = 120.0  # seconds – long enough for slow public servers

_dead_urls: set[str] = set()   # backends that returned 401/403 — never retry
_results_path: Path | None = None  # set in main(); used by _mark_dead to persist

# one shared async httpx client
_http_client: httpx.AsyncClient | None = None


# ---------------------------------------------------------------------------
# /v1/models
# ---------------------------------------------------------------------------

@app.get("/v1/models")
async def list_models():
    now = int(time.time())
    model_list = [
        {
            "id":       g["model_id"],
            "object":   "model",
            "created":  now,
            "owned_by": "llama.cpp",
            "backends": len(g["backends"]),
            "n_params": g["n_params"],
            "n_ctx_train": g["n_ctx_train"],
        }
        for g in sorted(GROUPS.values(), key=lambda x: x.get("n_params") or 0, reverse=True)
    ]
    return {"object": "list", "data": model_list}


# ---------------------------------------------------------------------------
# Retry-aware proxy helpers
# ---------------------------------------------------------------------------

# HTTP status codes that mean "this backend won't serve us" — try the next one
_RETRY_STATUSES = {401, 403}


def _get_group(model_id: str) -> dict:
    """Return the model group for model_id, raising 404 if unknown."""
    group = GROUPS.get(model_id)
    if not group:
        lower = model_id.lower()
        for key, g in GROUPS.items():
            if key.lower().startswith(lower) or lower in key.lower():
                group = g
                break
    if not group:
        raise HTTPException(
            status_code=404,
            detail=f"No backends found for model '{model_id}'. "
                   f"Call GET /v1/models for a list of available models.",
        )
    return group


def _fwd_headers(headers: dict) -> dict:
    return {k: v for k, v in headers.items()
            if k.lower() not in ("host", "content-length", "authorization")}


def _mark_dead(url: str) -> None:
    """Permanently remove a backend that returned 401/403 and persist to the results JSON."""
    if url in _dead_urls:
        return
    _dead_urls.add(url)
    log.warning("Marking backend %s as DEAD (401/403) — removing from rotation", url)

    # Remove from all in-memory groups and rebuild their cycles
    for g in GROUPS.values():
        before = len(g["backends"])
        g["backends"] = [b for b in g["backends"] if b["url"] != url]
        if len(g["backends"]) < before:
            g["_cycle"] = itertools.cycle(g["backends"]) if g["backends"] else itertools.cycle([])

    # Persist dead=true to the results JSON
    if _results_path and _results_path.exists():
        try:
            data = json.loads(_results_path.read_text())
            marked = 0
            for result in data.get("results", []):
                if result.get("url") == url:
                    result["dead"] = True
                    marked += 1
            if marked:
                _results_path.write_text(json.dumps(data, indent=2))
                log.info("Persisted dead=true for %s in %s", url, _results_path.name)
        except Exception as e:
            log.error("Failed to persist dead backend %s: %s", url, e)


async def _post_with_retry(group: dict, path: str, fwd_body: bytes, hdrs: dict) -> httpx.Response:
    """POST to backends in round-robin order, retrying on 401/403 or connection errors."""
    n = len(group["backends"])
    if n == 0:
        raise HTTPException(status_code=503,
                            detail=f"No live backends remaining for '{group['model_id']}'")
    last_resp = None
    last_err: Exception | None = None

    for attempt in range(n):
        backend = next(group["_cycle"])
        url = backend["url"].rstrip("/") + path
        try:
            resp = await _http_client.post(url, content=fwd_body, headers=hdrs, timeout=PROXY_TIMEOUT)
            if resp.status_code in _RETRY_STATUSES:
                log.warning("Backend %s → %d, marking dead and retrying next (%d/%d)",
                            backend["url"], resp.status_code, attempt + 1, n)
                _mark_dead(backend["url"])
                last_resp = resp
                continue
            return resp
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            log.warning("Backend %s unreachable: %s, retrying next (%d/%d)",
                        backend["url"], e, attempt + 1, n)
            last_err = e

    if last_resp is not None:
        return last_resp  # all returned 401/403 — surface the last one
    raise HTTPException(status_code=502, detail=f"All {n} backends failed: {last_err}")


async def _stream_with_retry(group: dict, path: str, fwd_body: bytes, hdrs: dict):
    """Async generator: streams from the first backend that doesn't 401/403."""
    n = len(group["backends"])
    if n == 0:
        err = json.dumps({"error": {"message": f"No live backends remaining for '{group['model_id']}'.",
                                    "type": "proxy_error", "code": 503}})
        yield f"data: {err}\n\ndata: [DONE]\n\n".encode()
        return

    for attempt in range(n):
        backend = next(group["_cycle"])
        url = backend["url"].rstrip("/") + path
        try:
            async with _http_client.stream("POST", url, content=fwd_body,
                                           headers=hdrs, timeout=PROXY_TIMEOUT) as resp:
                if resp.status_code in _RETRY_STATUSES:
                    log.warning("Backend %s → %d (stream), marking dead and retrying next (%d/%d)",
                                backend["url"], resp.status_code, attempt + 1, n)
                    _mark_dead(backend["url"])
                    continue
                async for chunk in resp.aiter_bytes():
                    yield chunk
                return  # success
        except (httpx.TimeoutException, httpx.ConnectError) as e:
            log.warning("Backend %s unreachable (stream): %s, retrying next (%d/%d)",
                        backend["url"], e, attempt + 1, n)

    err = json.dumps({"error": {"message": f"All {n} backends returned 401/403 or were unreachable",
                                "type": "proxy_error", "code": 502}})
    yield f"data: {err}\n\ndata: [DONE]\n\n".encode()


# ---------------------------------------------------------------------------
# Stream inspection helper
# ---------------------------------------------------------------------------

async def _inspect_stream(gen, label: str):
    """Wraps a stream generator to surface inline errors and log completion stats."""
    first = True
    total_bytes = 0
    has_content = False
    t0 = time.monotonic()
    async for chunk in gen:
        if first:
            first = False
            decoded = chunk.decode("utf-8", errors="replace")
            if '"error"' in decoded:
                log.warning("%s stream — error in first chunk: %.800s", label, decoded.strip())
            else:
                # Detect immediate stop with empty delta (model generated nothing)
                try:
                    # SSE lines look like "data: {...}\n\n"
                    for line in decoded.splitlines():
                        if line.startswith("data:") and line.strip() != "data: [DONE]":
                            payload = json.loads(line[5:].strip())
                            choices = payload.get("choices", [])
                            if choices:
                                delta = choices[0].get("delta", {})
                                finish = choices[0].get("finish_reason")
                                if finish and not delta.get("content") and not delta.get("tool_calls"):
                                    log.warning("%s stream — immediate stop with empty delta "
                                                "(context overflow or refusal). finish_reason=%s",
                                                label, finish)
                                elif delta.get("content"):
                                    has_content = True
                except Exception:
                    pass
                log.debug("%s stream — first chunk: %.200s", label, decoded.strip())
        else:
            # Track whether any content ever arrived
            if not has_content:
                try:
                    decoded = chunk.decode("utf-8", errors="replace")
                    for line in decoded.splitlines():
                        if line.startswith("data:") and line.strip() != "data: [DONE]":
                            payload = json.loads(line[5:].strip())
                            for choice in payload.get("choices", []):
                                if choice.get("delta", {}).get("content"):
                                    has_content = True
                                    break
                except Exception:
                    pass
        total_bytes += len(chunk)
        yield chunk
    elapsed = time.monotonic() - t0
    if not has_content:
        log.warning("%s stream complete — NO content tokens received — %.1f KB in %.2fs",
                    label, total_bytes / 1024, elapsed)
    else:
        log.info("%s stream complete — %.1f KB in %.2fs", label, total_bytes / 1024, elapsed)


# ---------------------------------------------------------------------------
# /v1/chat/completions
# ---------------------------------------------------------------------------

@app.post("/v1/chat/completions")
async def chat_completions(request: Request):
    body_bytes = await request.body()
    try:
        body_json = json.loads(body_bytes)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    model_id = body_json.get("model", "")
    stream   = body_json.get("stream", False)
    group    = _get_group(model_id)
    fwd_body = json.dumps({**body_json, "model": model_id}).encode()
    hdrs     = _fwd_headers(dict(request.headers))
    path     = "/v1/chat/completions"

    log.info("CHAT  model=%s  backends=%d  stream=%s", model_id, len(group["backends"]), stream)
    msgs = body_json.get("messages", [])
    if msgs:
        last = msgs[-1]
        content = last.get("content", "")
        preview = content[:120] if isinstance(content, str) else str(content)[:120]
        # rough token estimate: ~4 chars/token across all messages
        total_chars = sum(len(str(m.get("content") or "")) for m in msgs)
        log.debug("CHAT  messages=%d  ~%d tokens  last_role=%s  preview=%.120s",
                  len(msgs), total_chars // 4, last.get("role"), preview)

    if stream:
        label = f"CHAT  model={model_id}"
        return StreamingResponse(_inspect_stream(_stream_with_retry(group, path, fwd_body, hdrs), label),
                                 media_type="text/event-stream")
    else:
        resp = await _post_with_retry(group, path, fwd_body, hdrs)
        try:
            resp_json = resp.json()
            if resp.status_code >= 400 or "error" in resp_json:
                log.warning("CHAT  resp status=%d: %.800s", resp.status_code, json.dumps(resp_json)[:800])
            else:
                usage = resp_json.get("usage", {})
                log.info("CHAT  resp status=%d  usage=%s", resp.status_code, usage)
            return JSONResponse(status_code=resp.status_code, content=resp_json)
        except Exception:
            log.warning("CHAT  resp status=%d non-JSON: %.500s", resp.status_code, resp.text[:500])
            return JSONResponse(status_code=resp.status_code, content={"raw": resp.text})


# ---------------------------------------------------------------------------
# /v1/completions  (legacy)
# ---------------------------------------------------------------------------

@app.post("/v1/completions")
async def completions(request: Request):
    body_bytes = await request.body()
    try:
        body_json = json.loads(body_bytes)
    except json.JSONDecodeError as e:
        raise HTTPException(status_code=400, detail=f"Invalid JSON: {e}")

    model_id = body_json.get("model", "")
    stream   = body_json.get("stream", False)
    group    = _get_group(model_id)
    hdrs     = _fwd_headers(dict(request.headers))
    path     = "/v1/completions"

    log.info("COMPL model=%s  backends=%d  stream=%s", model_id, len(group["backends"]), stream)
    prompt = body_json.get("prompt", "")
    if prompt:
        preview = prompt[:120] if isinstance(prompt, str) else str(prompt)[:120]
        log.debug("COMPL prompt preview: %.120s", preview)

    if stream:
        label = f"COMPL model={model_id}"
        return StreamingResponse(_inspect_stream(_stream_with_retry(group, path, body_bytes, hdrs), label),
                                 media_type="text/event-stream")
    else:
        resp = await _post_with_retry(group, path, body_bytes, hdrs)
        try:
            resp_json = resp.json()
            if resp.status_code >= 400 or "error" in resp_json:
                log.warning("COMPL resp status=%d: %.800s", resp.status_code, json.dumps(resp_json)[:800])
            else:
                usage = resp_json.get("usage", {})
                log.info("COMPL resp status=%d  usage=%s", resp.status_code, usage)
            return JSONResponse(status_code=resp.status_code, content=resp_json)
        except Exception:
            log.warning("COMPL resp status=%d non-JSON: %.500s", resp.status_code, resp.text[:500])
            return JSONResponse(status_code=resp.status_code, content={"raw": resp.text})


# ---------------------------------------------------------------------------
# /v1/backends  (bonus: inspect the pool)
# ---------------------------------------------------------------------------

@app.get("/v1/backends")
async def list_backends(model: str | None = None):
    if model:
        group = GROUPS.get(model)
        if not group:
            raise HTTPException(status_code=404, detail=f"Unknown model '{model}'")
        return {"model": model, "backends": group["backends"]}
    return {
        m: {"count": len(g["backends"]), "backends": g["backends"]}
        for m, g in sorted(GROUPS.items(), key=lambda x: x[1].get("n_params") or 0, reverse=True)
    }


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="OpenAI-compatible proxy for llama.cpp servers")
    parser.add_argument("--port",    type=int,  default=8080, help="Port to listen on (default 8080)")
    parser.add_argument("--host",    default="127.0.0.1",    help="Host to bind (default 127.0.0.1)")
    parser.add_argument("--results", default="llama_cpp_models_results.json",
                        help="Path to the models results JSON")
    parser.add_argument("--timeout", type=float, default=120.0,
                        help="Per-request timeout in seconds (default 120)")
    parser.add_argument("--log-level", default="info",
                        choices=["debug", "info", "warning", "error", "critical"],
                        help="Log level for both the proxy and uvicorn (default info)")
    args = parser.parse_args()

    logging.getLogger().setLevel(args.log_level.upper())
    log.setLevel(args.log_level.upper())

    PROXY_TIMEOUT = args.timeout
    results_path  = Path(args.results)
    if not results_path.is_absolute():
        results_path = Path(__file__).parent / results_path
    _results_path = results_path

    GROUPS.update(load_backends(results_path))

    log.info("Starting llama-proxy on %s:%d with %d model groups", args.host, args.port, len(GROUPS))
    log.info("OpenAI base_url → http://%s:%d/v1", args.host, args.port)

    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)
