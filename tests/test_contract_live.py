import json
import os
import unittest
import urllib.request


class LiveKnowledgeContractTests(unittest.TestCase):
    @unittest.skipUnless(os.getenv("WEKNORA_LIVE_TEST") == "1", "live WeKnora test disabled")
    def test_search_exposes_stable_source_metadata(self):
        base_url = os.environ["WEKNORA_BASE_URL"].rstrip("/")
        payload = json.dumps({
            "query": os.getenv("WEKNORA_LIVE_QUERY", "新员工入职"),
            "knowledge_base_ids": os.environ["WEKNORA_KNOWLEDGE_BASE_IDS"].split(","),
        }).encode()
        request = urllib.request.Request(
            f"{base_url}/api/v1/knowledge-search",
            data=payload,
            headers={
                "Content-Type": "application/json",
                "X-API-Key": os.environ["WEKNORA_API_KEY"],
            },
            method="POST",
        )
        with urllib.request.urlopen(request, timeout=15) as response:
            decoded = json.load(response)
        self.assertTrue(decoded["success"])
        self.assertTrue(decoded["data"], "live query returned no evidence")
        for result in decoded["data"]:
            for field in ("id", "knowledge_id", "knowledge_title", "score", "knowledge_base_id"):
                self.assertIn(field, result)
            self.assertTrue(result.get("knowledge_title") or result.get("knowledge_filename"))
            self.assertIn("knowledge_base_name", result)


if __name__ == "__main__":
    unittest.main()
