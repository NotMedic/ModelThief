"""
test_proxy.py — Quick test of the llama_proxy OpenAI-compatible API.

Usage:
    python test_proxy.py                        # chat with the biggest available model
    python test_proxy.py --model "Qwen_QwQ-32B (33B)"
    python test_proxy.py --list                 # just list available models
    python test_proxy.py --prompt "Write a haiku about distributed computing"
"""

import argparse
import json
import sys

try:
    from openai import OpenAI
except ImportError:
    print("openai package not found — installing...")
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "openai"])
    from openai import OpenAI

BASE_URL = "http://localhost:8080/v1"


def get_models(client: OpenAI) -> list[dict]:
    resp = client.models.list()
    return resp.data


def pick_model(models: list, prefer: str | None) -> str:
    if prefer:
        # exact match first
        for m in models:
            if m.id == prefer:
                return m.id
        # fuzzy
        lower = prefer.lower()
        for m in models:
            if lower in m.id.lower():
                return m.id
        print(f"[warn] Model '{prefer}' not found, falling back to largest available.")
    # default: first model (already sorted by size desc by the proxy)
    return models[0].id


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", default=BASE_URL)
    parser.add_argument("--model",    default=None, help="Model id (or partial name)")
    parser.add_argument("--prompt",   default="Say hello and tell me one interesting fact about yourself in 2-3 sentences.")
    parser.add_argument("--list",     action="store_true", help="List models and exit")
    parser.add_argument("--stream",   action="store_true", help="Stream the response")
    args = parser.parse_args()

    client = OpenAI(base_url=args.base_url, api_key="none")

    # --- fetch model list (always needed for model selection) ---
    models = get_models(client)
    if not models:
        print(f"No models returned — is llama_proxy.py running at {args.base_url}?")
        sys.exit(1)

    if args.list:
        print(f"\n{'Model':<50} {'Backends':>8}  {'Params':>10}  {'Ctx':>8}")
        print("-" * 82)
        for m in models:
            raw = m.model_dump() if hasattr(m, "model_dump") else vars(m)
            backends = raw.get("backends", "?")
            n_params = raw.get("n_params")
            n_ctx    = raw.get("n_ctx_train")
            p_s = f"{n_params/1e9:.0f}B" if n_params and n_params >= 1e9 else (f"{n_params/1e6:.0f}M" if n_params and n_params >= 1e6 else str(n_params or "?"))
            c_s = f"{n_ctx//1000}K" if n_ctx and n_ctx >= 1000 else (str(n_ctx) if n_ctx else "?")
            print(f"{m.id:<50} {str(backends):>8}  {p_s:>10}  {c_s:>8}")
        return

    # --- run a chat completion ---
    chosen = pick_model(models, args.model)
    print(f"\n{'='*60}")
    print(f"Model    : {chosen}")
    print(f"Prompt   : {args.prompt}")
    print(f"Streaming: {args.stream}")
    print(f"{'='*60}\n")

    messages = [{"role": "user", "content": args.prompt}]

    if args.stream:
        with client.chat.completions.create(
            model=chosen,
            messages=messages,
            stream=True,
        ) as stream:
            for chunk in stream:
                delta = chunk.choices[0].delta.content
                if delta:
                    print(delta, end="", flush=True)
        print()
    else:
        resp = client.chat.completions.create(
            model=chosen,
            messages=messages,
        )
        print(resp.choices[0].message.content)
        print(f"\n[usage] prompt_tokens={resp.usage.prompt_tokens}  completion_tokens={resp.usage.completion_tokens}")


if __name__ == "__main__":
    main()
