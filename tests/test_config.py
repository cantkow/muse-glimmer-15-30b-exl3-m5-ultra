"""Unit tests for recipe.toml defaults, CLI overrides, validation, and launchd plist rendering."""

from __future__ import annotations

import plistlib
import unittest

from mac import config, launchd


class RecipeConfigTests(unittest.TestCase):
    def test_defaults_validate_and_enable_exl3_dflash2_vision(self) -> None:
        s = config.load(environ={})
        self.assertEqual(config.validate(s), [])
        self.assertEqual(s.repo, "BobClawblaw/Muse-Glimmer-1.5-30B-EXL3-4bpw-mcg")
        self.assertEqual(s.drafter_repo, "meta-models/Muse-Glimmer-1.5-30B-assistant")
        args = s.serve_args()
        self.assertIn("--context", args)
        self.assertEqual(args[args.index("--context") + 1], "1048576")
        self.assertIn("--parallel", args)
        self.assertEqual(args[args.index("--parallel") + 1], "2")
        self.assertNotIn("--no-drafts", args)
        self.assertIn("--drafter", args)
        self.assertIn("models--meta-models--Muse-Glimmer-1.5-30B-assistant", args[args.index("--drafter") + 1])
        self.assertIn("--vision", args)
        self.assertIn("--vision-pdf", args)
        self.assertIn("--temperature", args)
        self.assertEqual(args[args.index("--temperature") + 1], "1.0")
        self.assertIn("--top-p", args)
        self.assertEqual(args[args.index("--top-p") + 1], "0.95")
        self.assertIn("--top-k", args)
        self.assertEqual(args[args.index("--top-k") + 1], "64")
        self.assertIn("--api-key", args)
        self.assertEqual(args[args.index("--api-key") + 1], "apikey")

    def test_native_1m_context_validates(self) -> None:
        s = config.load(environ={"CONTEXT": "1048576"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertEqual(args[args.index("--context") + 1], "1048576")

    def test_context_exceeding_1m_fails_validation(self) -> None:
        s = config.load(environ={"CONTEXT": "1048577"})
        problems = config.validate(s)
        self.assertTrue(any("serve.context" in p for p in problems))

    def test_reference_profile_disables_drafts(self) -> None:
        s = config.load(environ={"PROFILE": "reference"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--no-drafts", args)
        self.assertNotIn("--drafter", args)

    def test_local_drafter_override(self) -> None:
        s = config.load(environ={"DRAFTER": "/tmp/Muse-Glimmer-1.5-30B-assistant"})
        self.assertEqual(config.validate(s), [])
        args = s.serve_args()
        self.assertIn("--drafter", args)
        self.assertEqual(args[args.index("--drafter") + 1], "/tmp/Muse-Glimmer-1.5-30B-assistant")

    def test_launchd_renders_valid_plist(self) -> None:
        s = config.load(environ={})
        xml = launchd.render(s, host="0.0.0.0", port=8888)
        data = plistlib.loads(xml.encode("utf-8"))
        self.assertEqual(data["Label"], launchd.LABEL)
        self.assertEqual(data["EnvironmentVariables"]["PORT"], "8888")


if __name__ == "__main__":
    unittest.main()
