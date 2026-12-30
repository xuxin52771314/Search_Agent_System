import argparse
import asyncio
import hashlib
import json
import os
import re
import tomllib
from pathlib import Path

import httpx
from dotenv import load_dotenv

from datasets_aa import SIZES, load, sample
from key_guard import CREDENTIALS, check_output
from report import summary, write

BASE = Path(__file__).resolve().parent
load_dotenv(BASE / ".env")
load_dotenv(CREDENTIALS)


def plan(args, providers):
    jobs = {
        s: sample(s, None if args.full else args.limit, args.seed) for s in args.suites
    }
    model = os.getenv("AA_MODEL", "gpt-5.6-luna")
    prices = {
        k: float(os.environ["AA_" + k.upper()])
        if os.getenv("AA_" + k.upper())
        else None
        for k in ("input", "cached", "output", "output_tps")
    }
    fingerprint = hashlib.sha256(json.dumps(jobs, sort_keys=True).encode())
    for module in ("evaluate.py", "search_tools.py", "datasets_aa.py"):
        fingerprint.update((BASE / module).read_bytes())
    manifest = {
        "model": model,
        "context": int(os.getenv("AA_CONTEXT", "400000")),
        "endpoint": "https://cn.huayanapi.com:27502/v1",
        "max_output_tokens": int(os.getenv("AA_MAX_OUTPUT_TOKENS", "2000")),
        "judge_endpoint": "https://cn.huayanapi.com:27502/v1"
        if args.judge == "huayan"
        else os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1"),
        "judge_provider": args.judge,
        "judge_model": os.getenv("AA_JUDGE_MODEL", "gpt-5.6-luna"),
        "seed": args.seed,
        "providers": providers,
        "prices": prices,
        "tasks": {s: [t["id"] for t in batch] for s, batch in jobs.items()},
        "fingerprint": fingerprint.hexdigest(),
    }
    if args.regrade_from:
        if (
            not re.fullmatch(r"[A-Za-z0-9_-]+", args.regrade_from)
            or args.regrade_from == args.name
        ):
            raise SystemExit("Choose a different source run")
        source = json.loads(
            (BASE / "runs" / args.regrade_from / "manifest.json").read_text()
        )
        for field in (
            "tasks",
            "providers",
            "fingerprint",
            "model",
            "context",
            "max_output_tokens",
            "endpoint",
        ):
            if source[field] != manifest[field]:
                raise SystemExit(f"Source run differs in {field}")
        manifest["regrade_from"] = args.regrade_from
    return manifest, [t for batch in jobs.values() for t in batch]


async def run(root, manifest, tasks, workers):
    from openai import AsyncOpenAI

    from evaluate import judge, make_client, solve

    root.mkdir(exist_ok=True, parents=True)
    path = root / "manifest.json"
    if path.exists():
        if json.loads(path.read_text()) != manifest:
            raise SystemExit(
                "Run settings, code or samples changed. Choose a new --name."
            )
    else:
        write(path, manifest)
    client = make_client(manifest)
    sem = asyncio.Semaphore(workers)
    failures = []

    async def one(name, cfg, task):
        folder = root / name
        folder.mkdir(exist_ok=True)
        dest = folder / (task["id"] + ".json")
        async with sem:
            row = json.loads(dest.read_text()) if dest.exists() else None
            if row and "score" in row:
                return
            try:
                if row is None and manifest.get("regrade_from"):
                    source = root.parent / manifest["regrade_from"] / name / dest.name
                    row = json.loads(source.read_text())
                    for field in ("score", "grade", "judge_usage"):
                        row.pop(field, None)
                    write(dest, row)
                if row is None:
                    row = await solve(task, client, cfg, http)
                    write(dest, row)
                row.update(
                    await judge(api, manifest["judge_model"], task, row["answer"])
                )
                write(dest, row)
                print(name, task["id"], round(row["score"], 4), flush=True)
            except Exception as exc:
                print(
                    name,
                    task["id"],
                    "judge" if dest.exists() else "answer",
                    type(exc).__name__,
                    getattr(exc, "status_code", ""),
                    flush=True,
                )
                failures.append(exc)

    try:
        async with (
            AsyncOpenAI(
                timeout=240,
                base_url=manifest["judge_endpoint"],
                api_key=os.environ["HUAYAN_API_KEY"]
                if manifest.get("judge_provider") == "huayan"
                else os.environ["OPENAI_API_KEY"],
            ) as api,
            httpx.AsyncClient(timeout=40) as http,
            asyncio.TaskGroup() as group,
        ):
            for task in tasks:
                for name, cfg in manifest["providers"].items():
                    group.create_task(one(name, cfg, task))
        if failures:
            raise ExceptionGroup("Some tasks failed", failures)
    finally:
        await client._client.close()
        summary(root)


def main():
    parser = argparse.ArgumentParser(description="Local AA Search Index proxy")
    parser.add_argument("command", choices=["prepare", "plan", "run", "report"])
    parser.add_argument("--name", default="pilot")
    parser.add_argument(
        "--regrade-from", help="Only judge existing answers from another run"
    )
    parser.add_argument("--judge", choices=["openai", "huayan"], default="openai")
    parser.add_argument("--providers", nargs="+", default=["baseline", "search_api"])
    parser.add_argument("--suites", nargs="+", choices=list(SIZES), default=list(SIZES))
    sizes = parser.add_mutually_exclusive_group()
    sizes.add_argument("--limit", type=int, default=1, help="per suite")
    sizes.add_argument("--full", action="store_true")
    parser.add_argument("--refresh", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    if (
        not re.fullmatch(r"[A-Za-z0-9_-]+", args.name)
        or min(args.limit, args.workers) < 1
    ):
        parser.error("Invalid name, limit or workers")
    root = BASE / "runs" / args.name
    if args.command == "report":
        if not (root / "manifest.json").exists():
            parser.error("Unknown run")
        summary(root)
        return
    if args.command == "prepare":
        for s in args.suites:
            print(s, len(load(s, prepare=True, refresh=args.refresh)))
        return
    configs = tomllib.loads((BASE / "providers.toml").read_text())
    configs["baseline"] = None
    for p in args.providers:
        if p not in configs or not re.fullmatch(r"[A-Za-z0-9_-]+", p):
            parser.error(f"Unknown provider {p}")
    providers = {p: configs[p] for p in args.providers}
    for config in providers.values():
        if config and "url_env" in config:
            config["url"] = os.getenv(config["url_env"], "").strip()
    manifest, tasks = plan(args, providers)
    check_output(json.dumps(manifest))
    print(
        manifest["model"],
        {s: len(v) for s, v in manifest["tasks"].items()},
        list(providers),
        len(tasks) * len(providers),
        "task runs",
    )
    missing = [
        k
        for k in ["HUAYAN_API_KEY"]
        + (["OPENAI_API_KEY"] if args.judge == "openai" else [])
        + [v["key"] for v in providers.values() if v]
        if not os.getenv(k)
    ]
    missing.extend(
        v["url_env"] for v in providers.values() if v and "url_env" in v and not v["url"]
    )
    if missing:
        print("Missing:", ", ".join(missing))
    if args.command == "plan":
        return
    if missing or any(v and "example.invalid" in v["url"] for v in providers.values()):
        parser.error("Configure API keys and endpoint before running")
    try:
        asyncio.run(run(root, manifest, tasks, args.workers))
    except ExceptionGroup:
        raise SystemExit(
            "Run interrupted. Review the failing stage above and repeat to resume."
        ) from None


if __name__ == "__main__":
    main()
