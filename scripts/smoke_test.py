#!/usr/bin/env python3
import json
import os
import sys
import time
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))
from support import load_plugin_module  # noqa: E402


def main() -> int:
    required = ("WEKNORA_BASE_URL", "WEKNORA_API_KEY", "WEKNORA_KNOWLEDGE_BASE_IDS")
    missing = [name for name in required if not os.getenv(name)]
    if missing:
        print(json.dumps({"status": "not_run", "missing": missing}))
        return 2
    plugin = load_plugin_module("__init__")
    started = time.monotonic()
    result = json.loads(plugin.run_knowledge_search({
        "query": os.getenv("SMOKE_QUERY", "新员工入职需要准备什么材料？"),
        "limit": 3,
    }))
    result["smoke_elapsed_ms"] = int((time.monotonic() - started) * 1000)
    result["citations_valid"] = all(
        item.get("citation_id") == f"S{index}"
        for index, item in enumerate(result.get("results", []), start=1)
    )
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if result.get("status") in {"ok", "no_reliable_evidence"} and result["citations_valid"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
