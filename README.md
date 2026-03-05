# ModelThief

Discover publicly exposed llama.cpp inference servers via Shodan, enumerate their models, filter out access-controlled endpoints, and serve the surviving pool through a single OpenAI-compatible proxy.

---

## Overview

The pipeline has four stages:

```
Shodan query  →  parse endpoints  →  fetch /v1/models  →  curate  →  proxy
```

1. **Shodan** — query for servers advertising `Server: llama.cpp` in their HTTP response headers.
2. **Parse** — extract IP, port, org, and geolocation from the Shodan JSON export into a normalised list.
3. **Fetch** — hit every endpoint's `/v1/models` concurrently and collect model metadata.
4. **Curate** — probe each server with a minimal chat completion request and mark 401/403 responders as dead.
5. **Proxy** — load the curated results and serve an OpenAI-compatible API that round-robins across all live backends.

---

## Requirements

Python 3.11+.

```
pip install -r requirements.txt
```

`requirements.txt`:
```
fastapi
httpx
uvicorn
openai
```

A [Shodan](https://www.shodan.io/) account is required for the discovery step. The free tier supports basic queries; a paid subscription is needed for large result sets and filter operators.

---

## Stage 1 — Shodan Discovery

### Query

Search for hosts that return `llama.cpp` in the `Server` HTTP response header:

```
http.headers.server:"llama.cpp"
```

From the Shodan web UI, export results as JSON (`.json.gz`). From the CLI:

```bash
shodan download llama_cpp_servers http.headers.server:"llama.cpp"
shodan convert llama_cpp_servers.json.gz json
```

This produces a newline-delimited JSON file where each line is a Shodan host record.

### Parse into llama_cpp_servers_parsed.json

The proxy and fetch scripts expect `llama_cpp_servers_parsed.json` with the following shape:

```json
{
  "all_servers": [
    {
      "ip":   "203.0.113.42",
      "port": 8080,
      "url":  "http://203.0.113.42:8080",
      "org":  "AS12345 Example ISP",
      "location": {
        "country_name": "Germany"
      }
    }
  ]
}
```

Parse the Shodan export into this format. Each Shodan host record contains the fields you need:

| Shodan field | Destination field |
|---|---|
| `ip_str` | `ip` |
| `port` | `port` |
| `org` | `org` |
| `location` | `location` (pass through) |

Construct `url` as `http://{ip}:{port}`. If the Shodan record indicates TLS (`ssl` key present or port 443/8443) use `https://`.

Example minimal parser snippet:

```python
import gzip, json
from pathlib import Path

records = []
with gzip.open("llama_cpp_servers.json.gz", "rt") as fh:
    for line in fh:
        h = json.loads(line)
        scheme = "https" if h.get("ssl") or h["port"] in (443, 8443) else "http"
        records.append({
            "ip":       h["ip_str"],
            "port":     h["port"],
            "url":      f"{scheme}://{h['ip_str']}:{h['port']}",
            "org":      h.get("org", ""),
            "location": h.get("location", {}),
        })

Path("llama_cpp_servers_parsed.json").write_text(
    json.dumps({"all_servers": records}, indent=2)
)
print(f"Parsed {len(records)} servers")
```

---

## Stage 2 — Fetch Models

`fetch_llama_models.py` reads `llama_cpp_servers_parsed.json`, hits every server's `/v1/models` endpoint concurrently, and writes results to `llama_cpp_models_results.json`.

```bash
python fetch_llama_models.py
```

**Tunables** (edit at the top of the file):

| Variable | Default | Description |
|---|---|---|
| `TIMEOUT` | `8.0` | Per-request timeout in seconds |
| `MAX_CONCURRENT` | `80` | Maximum simultaneous in-flight requests |

Each entry in the output `results` array records the server's URL, org, location, HTTP status, the raw `/v1/models` JSON response, and any error string. Servers that time out or refuse the connection are retained with `error` set; they are not automatically excluded so that `curate_backends.py` has a complete picture.

Sample output structure:

```json
{
  "fetched_at": "2026-03-05T12:00:00Z",
  "total_queried": 1842,
  "successful": 634,
  "failed": 1208,
  "elapsed_seconds": 29.4,
  "results": [
    {
      "ip": "203.0.113.42",
      "port": 8080,
      "url": "http://203.0.113.42:8080",
      "org": "AS12345 Example ISP",
      "location": {"country_name": "Germany"},
      "models_url": "http://203.0.113.42:8080/v1/models",
      "status": 200,
      "models": { "object": "list", "data": [ ... ] },
      "error": null
    }
  ]
}
```

---

## Stage 3 — Analyze (Optional)

`analyze_models.py` produces a quick summary of what was found without modifying any data. It prints the top 20 models by parameter count and by context window, along with their host country and server URL.

```bash
python analyze_models.py
```

This is informational only. Run it after fetch and before or after curation to get a sense of the pool.

---

## Stage 4 — Curate Backends

`curate_backends.py` probes every server that returned a valid model list with a minimal `POST /v1/chat/completions` request (`max_tokens: 1`). Servers that return 401 or 403 are marked `"dead": true` in the results JSON and will be ignored by the proxy.

```bash
python curate_backends.py
```

Options:

```
--results PATH       Path to results JSON (default: llama_cpp_models_results.json)
--concurrency N      Max simultaneous probes (default: 40)
--timeout FLOAT      Per-request timeout in seconds (default: 12.0)
--dry-run            Print what would be marked dead without writing
```

The script distinguishes three outcomes:

- **OK** — any non-401/403 response, including timeouts and 5xx errors. These remain in the pool. A server that is slow or temporarily overloaded is not permanently excluded.
- **DEAD** — 401 or 403. Marked `"dead": true`; excluded from the proxy entirely.
- **Unreachable** — connection error or timeout. Noted in output but not marked dead, since the server may become reachable later.

Re-run curation at any time to refresh the dead set.

---

## Stage 5 — Proxy

`llama_proxy.py` loads `llama_cpp_models_results.json`, groups all live backends by normalised model name and parameter count, and exposes an OpenAI-compatible HTTP API.

### Start

```bash
python llama_proxy.py
```

Options:

```
--port INT           Listen port (default: 8080)
--host STR           Bind address (default: 127.0.0.1)
--results PATH       Path to results JSON (default: llama_cpp_models_results.json)
--timeout FLOAT      Per-backend request timeout in seconds (default: 120)
--log-level LEVEL    debug | info | warning | error | critical (default: info)
```

### Endpoints

| Method | Path | Description |
|---|---|---|
| `GET` | `/v1/models` | List all model groups with backend count, parameter count, and context window |
| `POST` | `/v1/chat/completions` | OpenAI chat completions — streamed and non-streamed |
| `POST` | `/v1/completions` | Legacy completions |
| `GET` | `/v1/backends` | Inspect the backend pool; optionally filter by `?model=<id>` |

### Model Naming

Raw model IDs from llama.cpp servers include quantisation suffixes and shard identifiers (`Q4_K_M`, `IQ1_M`, `-00001-of-00013`, etc.). The proxy strips these to produce a canonical name, then appends the parameter count:

```
unsloth/Kimi-K2.5-Q4_K_M-00001-of-00013.gguf  →  "Kimi-K2.5 (1026B)"
DeepSeek-V3.2-UD-IQ1_M-00001-of-00005.gguf    →  "DeepSeek-V3.2 (?)"
```

Multiple backends running the same model (regardless of quantisation) are grouped together and served round-robin.

### Routing and Fault Tolerance

- Requests are routed to the next backend in the round-robin cycle for that model group.
- If a backend returns 401 or 403, it is immediately marked dead, removed from the rotation, and the request is retried on the next backend.
- If a backend is unreachable (connection error, timeout), the request is retried on the next backend.
- If all backends for a model are exhausted, the proxy returns 503.
- Dead backends are persisted back to the results JSON so the state survives a proxy restart.

### Usage with the OpenAI Python Client

```python
from openai import OpenAI

client = OpenAI(base_url="http://localhost:8080/v1", api_key="none")

# List available models
models = client.models.list()
for m in models.data:
    print(m.id)

# Chat completion
response = client.chat.completions.create(
    model="Kimi-K2.5 (1026B)",
    messages=[{"role": "user", "content": "Hello"}],
)
print(response.choices[0].message.content)

# Streaming
stream = client.chat.completions.create(
    model="DeepSeek-V3.2 (?)",
    messages=[{"role": "user", "content": "Hello"}],
    stream=True,
)
for chunk in stream:
    print(chunk.choices[0].delta.content or "", end="", flush=True)
```

The `api_key` value is ignored; pass any non-empty string to satisfy the client library.

---

## Full Pipeline

```bash
# 1. Export from Shodan and parse into llama_cpp_servers_parsed.json
#    (see Stage 1 above)

# 2. Fetch /v1/models from every discovered server
python fetch_llama_models.py

# 3. (Optional) Inspect what was found
python analyze_models.py

# 4. Mark access-controlled backends as dead
python curate_backends.py

# 5. Start the proxy
python llama_proxy.py --port 8080 --log-level info
```

---

## Files

| File | Purpose |
|---|---|
| `fetch_llama_models.py` | Concurrently query all discovered servers for their model lists |
| `analyze_models.py` | Print statistics on the collected model pool |
| `curate_backends.py` | Probe backends and mark 401/403 responders as dead |
| `llama_proxy.py` | OpenAI-compatible reverse proxy over the live backend pool |
| `requirements.txt` | Python dependencies |

---

## Notes

- All network activity targets publicly routable IPs on standard HTTP ports as discovered via Shodan. No authentication is bypassed; servers that require credentials are excluded, not circumvented.
- The proxy binds to `127.0.0.1` by default. Do not expose it to a public network interface without adding authentication, as it provides unauthenticated access to third-party inference capacity.
- Public llama.cpp servers are ephemeral. Re-run the fetch and curate stages periodically to refresh the pool.
- The results JSON is modified in place by both `curate_backends.py` and the proxy's runtime dead-marking logic. Keep a backup of the raw fetch output if you want to re-curate from scratch.
