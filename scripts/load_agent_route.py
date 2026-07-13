#!/usr/bin/env python3
import argparse
import concurrent.futures
import json
import os
import statistics
import sys
import time
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from benchmark_cases import BENCHMARK_CASES  # noqa: E402
from support import load_plugin_module  # noqa: E402


REQUIRED_ENV = ("WEKNORA_BASE_URL", "WEKNORA_API_KEY", "WEKNORA_AGENT_ID")


def percentile(values, percentile_value):
    ordered = sorted(values)
    if not ordered:
        return 0
    index = min(len(ordered) - 1, int(round((len(ordered) - 1) * percentile_value)))
    return ordered[index]


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="Load-test the WeKnora Agent route.")
    parser.add_argument("--users", type=int, default=20)
    parser.add_argument("--duration", type=int, default=120)
    args = parser.parse_args(argv)
    missing = [name for name in REQUIRED_ENV if not os.getenv(name)]
    if missing:
        print(json.dumps({
            "status": "not_run",
            "reason": "missing WeKnora Agent environment",
            "missing": missing,
        }))
        return 2

    agent_client = load_plugin_module("agent_client").WeKnoraAgentClient.from_environment()
    deadline = time.monotonic() + max(1, args.duration)

    def worker(worker_id):
        latencies, attempts, successes = [], 0, 0
        errors, modes = Counter(), Counter()
        session_id = ""
        try:
            session_id = agent_client.create_session()
            while time.monotonic() < deadline:
                case = BENCHMARK_CASES[(worker_id + attempts) % len(BENCHMARK_CASES)]
                started = time.monotonic()
                try:
                    request_id = f"load-{worker_id}-{attempts}"[-36:]
                    answer = agent_client.ask(session_id, case["question"], request_id)
                    successes += 1
                    modes["agent"] += 1 if answer.text else 0
                except Exception as exc:
                    errors[getattr(exc, "code", exc.__class__.__name__)] += 1
                latencies.append((time.monotonic() - started) * 1000)
                attempts += 1
        finally:
            if session_id:
                try:
                    agent_client.delete_session(session_id)
                except Exception as exc:
                    errors[f"delete_{getattr(exc, 'code', exc.__class__.__name__)}"] += 1
        return latencies, successes, attempts, errors, modes

    with concurrent.futures.ThreadPoolExecutor(max_workers=max(1, args.users)) as executor:
        worker_results = list(executor.map(worker, range(max(1, args.users))))

    latencies = [latency for item in worker_results for latency in item[0]]
    successes = sum(item[1] for item in worker_results)
    attempts = sum(item[2] for item in worker_results)
    errors = Counter()
    modes = Counter()
    for _latencies, _successes, _attempts, item_errors, item_modes in worker_results:
        errors.update(item_errors)
        modes.update(item_modes)
    report = {
        "status": "completed",
        "users": max(1, args.users),
        "attempts": attempts,
        "successes": successes,
        "success_rate": successes / attempts if attempts else 0,
        "p50_ms": percentile(latencies, 0.50),
        "p95_ms": percentile(latencies, 0.95),
        "mean_ms": statistics.fmean(latencies) if latencies else 0,
        "error_codes": dict(sorted(errors.items())),
        "answer_modes": dict(sorted(modes.items())),
        "scope": "WeKnora Agent route; run Feishu pilot separately",
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
    return 0 if report["success_rate"] >= 0.95 else 1


if __name__ == "__main__":
    raise SystemExit(main())
