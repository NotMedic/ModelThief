"""
curate_backends.py — Test every live backend in llama_cpp_models_results.json
with a minimal chat completion and mark 401/403 responders as dead.

Run:
    python curate_backends.py
    python curate_backends.py --results llama_cpp_models_results.json --concurrency 40
    python curate_backends.py --dry-run    # show what would be marked, don't write
"""

import argparse
import asyncio
import json
import time
from pathlib import Path

import httpx

RESULTS_FILE = Path(__file__).parent / "llama_cpp_models_results.json"
TIMEOUT      = 12.0   # seconds — enough for a slow server to respond with an auth error
CONCURRENCY  = 40     # simultaneous in-flight requests

# Minimal prompt — we just want an auth response, not an actual completion
_TEST_MESSAGES = [{"role": "user", "content": "hi"}]
_TEST_PAYLOAD  = {"messages": _TEST_MESSAGES, "max_tokens": 1, "stream": False}

# Status codes that mean "dead to us"
_DEAD_STATUSES = {401, 403}


async def probe(
    client: httpx.AsyncClient,
    sem: asyncio.Semaphore,
    result: dict,
) -> tuple[str, int | str]:
    """
    Returns (url, status) where status is an int HTTP code, "ok", "timeout",
    or "error:<msg>".
    """
    url      = result["url"].rstrip("/")
    model_id = None

    # pick the first model id the server advertises
    models_blob = result.get("models")
    if isinstance(models_blob, dict):
        data = models_blob.get("data", [])
        if data:
            model_id = data[0].get("id")

    payload = {**_TEST_PAYLOAD, "model": model_id or ""}
    endpoint = url + "/v1/chat/completions"

    async with sem:
        try:
            resp = await client.post(
                endpoint,
                json=payload,
                timeout=TIMEOUT,
            )
            return url, resp.status_code
        except httpx.TimeoutException:
            return url, "timeout"
        except httpx.ConnectError as e:
            return url, f"conn_err"
        except Exception as e:
            return url, f"error:{type(e).__name__}"


async def main(results_path: Path, concurrency: int, dry_run: bool) -> None:
    data = json.loads(results_path.read_text())
    results = data.get("results", [])

    # Only probe servers that have models and aren't already dead
    candidates = [
        r for r in results
        if not r.get("dead")
        and isinstance(r.get("models"), dict)
        and r["models"].get("data")
    ]

    print(f"Probing {len(candidates)} live backends  "
          f"(concurrency={concurrency}, timeout={TIMEOUT}s)…")

    sem    = asyncio.Semaphore(concurrency)
    limits = httpx.Limits(max_connections=concurrency + 10, max_keepalive_connections=10)

    t0 = time.monotonic()
    async with httpx.AsyncClient(limits=limits, follow_redirects=True) as client:
        tasks   = [probe(client, sem, r) for r in candidates]
        probes  = await asyncio.gather(*tasks)
    elapsed = time.monotonic() - t0

    # Tally results
    url_to_status = dict(probes)
    dead_urls  = {url for url, st in probes if st in _DEAD_STATUSES}
    ok_urls    = {url for url, st in probes if isinstance(st, int) and st not in _DEAD_STATUSES}
    other_urls = {url for url, st in probes if url not in dead_urls and url not in ok_urls}

    print(f"\nDone in {elapsed:.1f}s")
    print(f"  OK (non-401/403):  {len(ok_urls)}")
    print(f"  DEAD (401/403):    {len(dead_urls)}")
    print(f"  Unreachable/other: {len(other_urls)}")

    if dead_urls:
        print(f"\nBackends to mark dead:")
        for url in sorted(dead_urls):
            print(f"  [{url_to_status[url]}] {url}")

    if other_urls:
        print(f"\nUnreachable backends (not marked dead, just offline):")
        for url in sorted(other_urls):
            print(f"  [{url_to_status[url]}] {url}")

    if dry_run:
        print("\n[dry-run] No changes written.")
        return

    if not dead_urls:
        print("\nNo dead backends found — nothing to update.")
        return

    # Mark dead in the JSON
    marked = 0
    for result in results:
        if result.get("url") in dead_urls:
            result["dead"] = True
            marked += 1

    results_path.write_text(json.dumps(data, indent=2))
    print(f"\nMarked {marked} backends as dead in {results_path.name}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Probe all llama.cpp backends and mark 401/403 as dead")
    parser.add_argument("--results",     default=str(RESULTS_FILE), help="Path to results JSON")
    parser.add_argument("--concurrency", type=int, default=CONCURRENCY, help="Max concurrent requests")
    parser.add_argument("--timeout",     type=float, default=TIMEOUT, help="Per-request timeout (s)")
    parser.add_argument("--dry-run",     action="store_true", help="Print results but don't write JSON")
    args = parser.parse_args()

    TIMEOUT     = args.timeout
    path        = Path(args.results)
    if not path.is_absolute():
        path = Path(__file__).parent / path

    asyncio.run(main(path, args.concurrency, args.dry_run))
