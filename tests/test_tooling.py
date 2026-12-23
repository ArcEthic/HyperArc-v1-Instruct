import json
import math
import re
import unittest

from helpers import load_definitions

ns = load_definitions("core/s03_utilities.py",
                      ["validate_json_schema", "_extract_json_payload", "parse_structured_output", "SafeToolRegistry"],
                      {"json": json, "math": math, "re": re})


class ToolingTests(unittest.TestCase):
    def test_fenced_json_is_validated(self):
        schema = {"type": "object", "required": ["n"], "properties": {"n": {"type": "integer"}}}
        self.assertTrue(ns["parse_structured_output"]('```json\n{"n": 2}\n```', schema)["valid"])
        self.assertFalse(ns["parse_structured_output"]('{"n": "two"}', schema)["valid"])

    def test_only_registered_tools_run(self):
        registry = ns["SafeToolRegistry"]()
        registry.register("add", lambda a, b: a + b, {"type": "object", "required": ["a", "b"]})
        self.assertEqual(registry.invoke("add", {"a": 2, "b": 3})["result"], 5)
        self.assertEqual(registry.invoke("os_system", {})["error"], "tool_not_allowed")


if __name__ == "__main__":
    unittest.main()
