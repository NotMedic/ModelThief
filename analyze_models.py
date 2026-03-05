import json

d = json.load(open("llama_cpp_models_results.json"))

models = []
for r in d["results"]:
    m = r.get("models")
    if not m or not isinstance(m, dict):
        continue
    for entry in m.get("data", []):
        meta = entry.get("meta", {})
        models.append({
            "id": entry.get("id", "?"),
            "server": r["url"],
            "org": r.get("org", "?"),
            "country": (r.get("location") or {}).get("country_name", "?"),
            "n_params": meta.get("n_params"),
            "n_ctx_train": meta.get("n_ctx_train"),
            "size_bytes": meta.get("size"),
            "n_embd": meta.get("n_embd"),
        })

print(f"Total model entries: {len(models)}")
print(f"With param counts:   {sum(1 for m in models if m['n_params'])}")
print(f"With ctx window:     {sum(1 for m in models if m['n_ctx_train'])}")

def fmt_b(n):
    if n is None:
        return "?"
    if n >= 1e9:
        return f"{n/1e9:.1f}B"
    if n >= 1e6:
        return f"{n/1e6:.1f}M"
    return str(n)

def fmt_gb(n):
    if n is None:
        return "?"
    return f"{n/1e9:.2f} GB"

def fmt_k(n):
    if n is None:
        return "?"
    if n >= 1000:
        return f"{n//1000}K"
    return str(n)

# --- Top 20 by parameter count ---
by_params = sorted([m for m in models if m["n_params"]], key=lambda x: x["n_params"], reverse=True)
print("\n=== TOP 20 LARGEST MODELS (by parameter count) ===")
print(f"{'Params':>8}  {'Ctx':>7}  {'Size':>9}  {'Country':<20}  Model ID")
print("-" * 90)
for m in by_params[:20]:
    print(f"{fmt_b(m['n_params']):>8}  {fmt_k(m['n_ctx_train']):>7}  {fmt_gb(m['size_bytes']):>9}  {m['country']:<20}  {m['id']}")
    print(f"{'':>8}  {'':>7}  {'':>9}  {m['server']}")

# --- Top 20 by context window ---
by_ctx = sorted([m for m in models if m["n_ctx_train"]], key=lambda x: x["n_ctx_train"], reverse=True)
print("\n=== TOP 20 LARGEST CONTEXT WINDOWS ===")
print(f"{'Ctx':>10}  {'Params':>8}  {'Country':<20}  Model ID")
print("-" * 80)
for m in by_ctx[:20]:
    print(f"{fmt_k(m['n_ctx_train']):>10}  {fmt_b(m['n_params']):>8}  {m['country']:<20}  {m['id']}")
    print(f"{'':>10}  {'':>8}  {m['server']}")
