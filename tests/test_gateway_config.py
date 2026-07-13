from copy import deepcopy
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]


def parse_env(text: str):
    return {
        line.split("=", 1)[0]: line.split("=", 1)[1]
        for line in text.splitlines()
        if line and not line.startswith("#") and "=" in line
    }


def parse_mapping_yaml(text: str):
    """Parse the nested mapping subset used by config.yaml without dependencies."""
    root = {}
    stack = [(-1, root)]
    for raw_line in text.splitlines():
        content = raw_line.lstrip(" ")
        if not content or content.startswith("#") or content.startswith("-"):
            continue
        indent = len(raw_line) - len(content)
        key, separator, raw_value = content.partition(":")
        if not separator:
            raise ValueError(f"invalid YAML mapping line: {raw_line!r}")

        while stack[-1][0] >= indent:
            stack.pop()
        parent = stack[-1][1]
        value = raw_value.strip()
        if not value:
            child = {}
            parent[key] = child
            stack.append((indent, child))
        elif value in {"true", "false"}:
            parent[key] = value == "true"
        elif value.startswith(('"', "'")) and value.endswith(value[0]):
            parent[key] = value[1:-1]
        else:
            parent[key] = value
    return root


class GatewayConfigTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config = (ROOT / "config" / "config.yaml").read_text(encoding="utf-8")
        cls.parsed_config = parse_mapping_yaml(cls.config)
        cls.env = parse_env((ROOT / ".env.example").read_text(encoding="utf-8"))
        cls.compose = (ROOT / "compose.yaml").read_text(encoding="utf-8")

    def test_only_feishu_platform_is_explicitly_enabled(self):
        platform_block = self.config.split("platforms:", 1)[1].split("skills:", 1)[0]
        self.assertIn("feishu:", platform_block)
        self.assertIn("enabled: true", platform_block)
        for platform in ("telegram", "discord", "slack", "dingtalk", "wecom"):
            self.assertNotIn(f"{platform}:", platform_block)

    def test_feishu_uses_one_websocket_entrypoint_and_rejects_groups(self):
        self.assertEqual("websocket", self.env["FEISHU_CONNECTION_MODE"])
        self.assertEqual("disabled", self.env["FEISHU_GROUP_POLICY"])
        self.assertEqual("none", self.env["FEISHU_ALLOW_BOTS"])
        self.assertNotIn("FEISHU_WEBHOOK", self.env)
        self.assertIn("default_group_policy: disabled", self.config)

    def test_employee_sessions_are_isolated_and_bounded(self):
        self.assertIn("group_sessions_per_user: true", self.config)
        self.assertIn("max_concurrent_sessions: 10", self.config)
        self.assertIn("busy_input_mode: queue", self.config)

    def test_long_term_personalization_and_skill_nudges_are_disabled(self):
        self.assertIn("memory_enabled: false", self.config)
        self.assertIn("user_profile_enabled: false", self.config)
        self.assertIn("creation_nudge_interval: 0", self.config)

    def test_sessions_survive_container_restart(self):
        self.assertIn("hermes-sessions:/opt/data/sessions", self.compose)
        self.assertIn("hermes-data:/opt/data", self.compose)
        self.assertIn("restart: unless-stopped", self.compose)

    def test_all_tenant_users_can_dm_the_bot(self):
        self.assertEqual("true", self.env["FEISHU_ALLOW_ALL_USERS"])
        self.assertEqual("", self.env["FEISHU_ALLOWED_USERS"])

    def assert_feishu_buffering_contract(self, config):
        self.assertIs(config["streaming"]["enabled"], False)
        self.assertIs(config["display"]["interim_assistant_messages"], False)
        self.assertEqual("all", config["display"]["tool_progress"])
        self.assertEqual(
            "all", config["display"]["platforms"]["feishu"]["tool_progress"]
        )

    def test_feishu_buffers_assistant_content_but_keeps_tool_progress(self):
        self.assert_feishu_buffering_contract(self.parsed_config)

    def test_feishu_buffering_contract_rejects_settings_at_wrong_level(self):
        wrong_level = deepcopy(self.parsed_config)
        wrong_level["display"]["streaming"] = wrong_level.pop("streaming")
        with self.assertRaises((AssertionError, KeyError)):
            self.assert_feishu_buffering_contract(wrong_level)


if __name__ == "__main__":
    unittest.main()
