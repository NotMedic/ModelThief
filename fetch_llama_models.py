"""
Fetch /v1/models from every llama.cpp server in llama_cpp_servers_parsed.json
and write results to llama_cpp_models_results.json in the same directory.
"""

import asyncio
import json
import time
from pathlib import Path

import httpx

INPUT_FILE = Path(__file__).parent / "llama_cpp_servers_parsed.json"
OUTPUT_FILE = Path(__file__).parent / "llama_cpp_models_results.json"

TIMEOUT = 8.0          # seconds per request
MAX_CONCURRENT = 80    # simultaneous in-flight requests


async def fetch_models(client: httpx.AsyncClient, sem: asyncio.Semaphore, server: dict) -> dict:
    url = server["url"].rstrip("/") + "/v1/models"
    result = {
        "ip": server["ip"],
        "port": server["port"],
        "url": server["url"],
        "org": server.get("org"),
        "location": server.get("location"),
        "models_url": url,
        "status": None,
        "models": None,
        "error": None,
    }
    async with sem:
        try:
            r = await client.get(url, timeout=TIMEOUT)
            result["status"] = r.status_code
            if r.status_code == 200:
                try:
                    result["models"] = r.json()
                except Exception:
                    result["models"] = r.text
            else:
                result["error"] = f"HTTP {r.status_code}"
        except httpx.TimeoutException:
            result["error"] = "timeout"
        except httpx.ConnectError as e:
            result["error"] = f"connect_error: {e}"
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
    return result


async def main():
    data = json.loads(INPUT_FILE.read_text())
    servers = data.get("all_servers", data.get("sample", []))
    print(f"Fetching /v1/models from {len(servers)} servers (timeout={TIMEOUT}s, concurrency={MAX_CONCURRENT})...")

    sem = asyncio.Semaphore(MAX_CONCURRENT)
    limits = httpx.Limits(max_connections=MAX_CONCURRENT + 10, max_keepalive_connections=20)

    t0 = time.monotonic()
    async with httpx.AsyncClient(limits=limits, follow_redirects=True) as client:
        tasks = [fetch_models(client, sem, s) for s in servers]
        results = await asyncio.gather(*tasks)
    elapsed = time.monotonic() - t0

    successes = [r for r in results if r["models"] is not None]
    errors = [r for r in results if r["error"] is not None]

    output = {
        "fetched_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "total_queried": len(results),
        "successful": len(successes),
        "failed": len(errors),
        "elapsed_seconds": round(elapsed, 1),
        "results": results,
    }

    OUTPUT_FILE.write_text(json.dumps(output, indent=2))
    print(f"Done in {elapsed:.1f}s — {len(successes)} responded, {len(errors)} failed.")
    print(f"Output saved to: {OUTPUT_FILE}")


if __name__ == "__main__":
    asyncio.run(main())
