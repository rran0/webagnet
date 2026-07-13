#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from benchmark_cases import BENCHMARK_CASES  # noqa: E402
from support import load_plugin_module  # noqa: E402


def percentile(values, percentile_value):
    ordered = sorted(values)
    if not ordered:
        return 0
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile_value)))
    return ordered[index]


def main() -> int:
    parser = argparse.ArgumentParser(description="Load-test the WeKnora knowledge path used by Hermes.")
    parser.add_argument("--users", type=int, default=10)
    parser.add_argument("--duration", type=int, default=120)
    args = parser.parse_args()
    if not all(os.getenv(name) for name in ("WEKNORA_BASE_URL", "WEKNORA_API_KEY", "WEKNORA_KNOWLEDGE_BASE_IDS")):
        print(json.dumps({"status": "not_run", "reason": "missing WeKnora environment"}))
        return 2
    client = load_plugin_module("client").WeKnoraClient.from_environment()
    deadline = time.monotonic() + max(1, args.duration)

    def worker(worker_id):
        latencies, successes, attempts = [], 0, 0
        while time.monotonic() < deadline:
            case = BENCHMARK_CASES[(worker_id + attempts) % len(BENCHMARK_CASES)]
            started = time.monotonic()
            try:
                client.search(case["question"], 5)
                successes += 1
            except Exception:
                pass
            latencies.append((time.monotonic() - started) * 1000)
            attempts += 1
        return latencies, successes, attempts

    with concurrent.futures.ThreadPoolExecutor(max_workers=args.users) as executor:
        worker_results = list(executor.map(worker, range(args.users)))
    latencies = [latency for item in worker_results for latency in item[0]]
    successes = sum(item[1] for item in worker_results)
    attempts = sum(item[2] for item in worker_results)
    report = {
        "status": "completed", "users": args.users, "attempts": attempts,
        "successes": successes, "success_rate": successes / attempts if attempts else 0,
        "p50_ms": percentile(latencies, 0.50), "p95_ms": percentile(latencies, 0.95),
        "mean_ms": statistics.fmean(latencies) if latencies else 0,
        "scope": "WeKnora atomic knowledge path; run Feishu pilot separately",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["success_rate"] >= 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())
