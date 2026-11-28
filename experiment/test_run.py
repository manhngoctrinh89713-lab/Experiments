"""Check the skill holdout and the task-specific PASTA selection."""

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


class CalibrationTests(unittest.TestCase):
    def test_entire_skills_are_held_out(self):
        rows = [
            {"instance_id": f"{skill}-{question}", "skill_annotations": [skill]}
            for skill in range(55)
            for question in range(20)
        ]
        splits = run.split_questions(rows, 42)
        self.assertEqual(splits, run.split_questions(list(reversed(rows)), 42))
        counts = {
            name: Counter(row["skill_annotations"][0] for row in subset)
            for name, subset in splits.items()
        }
        self.assertEqual(list(counts["test"].values()), [20] * 15)
        self.assertEqual(list(counts["profile"].values()), [5] * 40)
        self.assertEqual(list(counts["validation"].values()), [15] * 40)
        self.assertEqual(counts["profile"].keys(), counts["validation"].keys())
        self.assertFalse(counts["test"].keys() & counts["profile"].keys())
        selected = [row["instance_id"] for subset in splits.values() for row in subset]
        self.assertCountEqual(selected, [row["instance_id"] for row in rows])

    def test_profiles_individual_heads_then_chooses_k_on_validation(self):
        profile = [{"instance_id": "p", "skill_annotations": ["skill"]}]
        validation = [{"instance_id": "v", "skill_annotations": ["skill"]}]
        variants = {"skill": ("original", "focus", [(0, 2)])}
        config = SimpleNamespace(num_hidden_layers=2, num_attention_heads=2)
        local = SimpleNamespace(model=SimpleNamespace(config=config))
        calls = []

        def answer(_local, _grader, row, _variants, condition, heads, _args, *, temperature):
            self.assertEqual((condition, temperature), ("pasta", 0.0))
            head_set = {(layer, head) for layer, indices in heads.items() for head in indices}
            calls.append((row["instance_id"], head_set))
            if row["instance_id"] == "p":
                return {"correct": head_set == {(1, 1)}}
            return {"correct": head_set == {(1, 1), (0, 0)}}

        with TemporaryDirectory() as directory, patch.object(run, "answer", side_effect=answer):
            args = SimpleNamespace(out=Path(directory), alpha=0.01)
            with patch.object(run, "HEAD_COUNTS", (1, 2, 3)):
                heads = run.select_heads(args, local, None, variants, profile, validation)
                self.assertEqual(heads, {0: [0], 1: [1]})
                self.assertEqual(calls[:4], [("p", {(0, 0)}), ("p", {(0, 1)}),
                                             ("p", {(1, 0)}), ("p", {(1, 1)})])
                self.assertEqual(len(calls), 7)
                path = args.out / "evaluation" / "calibration.json"
                self.assertEqual(run.read_json(path)["k"], 2)
                path.unlink()
                self.assertEqual(run.select_heads(args, local, None, variants, profile, validation), heads)
                self.assertEqual(len(calls), 7)


if __name__ == "__main__":
    unittest.main()
