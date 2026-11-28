"""Check the fixed test sample, PASTA head map, and judge API routing."""

from collections import Counter
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import run


class JudgeApiTests(unittest.TestCase):
    def test_flash_uses_deepseek_credentials_and_disables_thinking(self):
        self.addCleanup(run.api_client.cache_clear)
        run.api_client.cache_clear()
        with patch.dict(os.environ, {"DEEPSEEK_API_KEY": "test-key"}, clear=True), patch("openai.OpenAI") as client:
            create = client.return_value.chat.completions.create
            create.return_value.choices = [SimpleNamespace(
                message=SimpleNamespace(content="[]"), finish_reason="stop",
            )]
            self.assertEqual(run.model_reply(None, run.DEEPSEEK_JUDGE, "judge", 128, 0.0), "[]")
            client.assert_called_once_with(base_url="https://api.deepseek.com", api_key="test-key", timeout=600)
            create.assert_called_once_with(
                model="deepseek-flash", messages=[{"role": "user", "content": "judge"}],
                max_tokens=128, temperature=0.0, extra_body={"thinking": {"type": "disabled"}},
            )


class EvaluationInputTests(unittest.TestCase):
    def test_selects_complete_skills_independently_of_input_order(self):
        rows = [
            {"instance_id": f"{skill}-{question}", "skill_annotations": [skill]}
            for skill in range(55)
            for question in range(20)
        ]
        selected = run.select_questions(rows, 42)
        self.assertEqual(selected, run.select_questions(list(reversed(rows)), 42))
        counts = Counter(row["skill_annotations"][0] for row in selected)
        self.assertEqual(list(counts.values()), [20] * 15)

    def test_loads_the_published_head_map(self):
        heads = run.load_head_config(run.DEFAULT_HEAD_CONFIG)
        self.assertEqual(set(heads), set(range(36)))
        self.assertEqual(sum(map(len, heads.values())), 500)
        self.assertTrue(all(0 <= head < 32 for indices in heads.values() for head in indices))

    def test_rejects_duplicate_head_indices(self):
        with TemporaryDirectory() as directory:
            path = Path(directory) / "heads.json"
            run.save_json(path, {"0": [1, 1]})
            with self.assertRaisesRegex(ValueError, "Invalid PASTA head map"):
                run.load_head_config(path)


if __name__ == "__main__":
    unittest.main()
