import json
import os
import tempfile
import unittest
from pathlib import Path

import prompt_bench


class TestPromptBench(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def test_load_dotenv_parses_quotes_and_comments(self) -> None:
        env_file = self.root / ".env"
        env_file.write_text(
            '# sample comment\nTEST_PB_KEY="secret-123"\nTEST_PB_MODEL=llama-3.1-8b-instant\n',
            encoding="utf-8",
        )
        os.environ.pop("TEST_PB_KEY", None)
        os.environ.pop("TEST_PB_MODEL", None)

        loaded = prompt_bench.load_dotenv(env_file)
        self.assertEqual(loaded["TEST_PB_KEY"], "secret-123")
        self.assertEqual(os.environ["TEST_PB_MODEL"], "llama-3.1-8b-instant")

        os.environ.pop("TEST_PB_KEY", None)
        os.environ.pop("TEST_PB_MODEL", None)

    def test_load_prompts_csv_and_json(self) -> None:
        csv_path = self.root / "prompts.csv"
        csv_path.write_text(
            'id,category,system,prompt,expected_keywords\n'
            'A1,code,Be brief,"Write a loop","for|range"\n',
            encoding="utf-8",
        )
        csv_cases = prompt_bench.load_prompts(csv_path)
        self.assertEqual(len(csv_cases), 1)
        self.assertEqual(csv_cases[0].case_id, "A1")
        self.assertEqual(csv_cases[0].expected_keywords, ["for", "range"])

        json_path = self.root / "prompts.json"
        json_path.write_text(
            json.dumps([{"id": "J1", "prompt": "Explain JSON", "expected_keywords": ["key", "value"]}]),
            encoding="utf-8",
        )
        json_cases = prompt_bench.load_prompts(json_path)
        self.assertEqual(len(json_cases), 1)
        self.assertEqual(json_cases[0].case_id, "J1")
        self.assertEqual(json_cases[0].expected_keywords, ["key", "value"])

    def test_mock_cli_generates_markdown_and_json_reports(self) -> None:
        csv_path = self.root / "in.csv"
        csv_path.write_text(
            'id,category,prompt,expected_keywords\n'
            'P01,qa,"Test prompt one","latency|JSON"\n'
            'P02,qa,"Test prompt two","nonexistent_term"\n',
            encoding="utf-8",
        )
        md_out = self.root / "report.md"
        json_out = self.root / "report.json"

        code = prompt_bench.main([
            str(csv_path),
            "--mock",
            "--output", str(md_out),
            "--json-out", str(json_out),
        ])
        self.assertEqual(code, 0)
        self.assertTrue(md_out.exists())
        self.assertTrue(json_out.exists())

        md_text = md_out.read_text(encoding="utf-8")
        self.assertIn("# LLM Prompt Evaluation Report", md_text)
        self.assertIn("| P01 |", md_text)
        self.assertIn("PASS", md_text)
        self.assertIn("PARTIAL", md_text)

        raw_json = json.loads(json_out.read_text(encoding="utf-8"))
        self.assertEqual(len(raw_json), 2)
        self.assertEqual(raw_json[0]["status"], "PASS")
        self.assertEqual(raw_json[1]["status"], "PARTIAL")
        self.assertEqual(raw_json[1]["missing_keywords"], ["nonexistent_term"])

    def test_handles_api_errors_gracefully(self) -> None:
        def failing_caller(**_kwargs):
            raise RuntimeError("Simulated 500 error")

        cases = [prompt_bench.PromptCase(case_id="E1", prompt="Hello", expected_keywords=["hi"])]
        results = prompt_bench.run_evaluation(
            cases=cases,
            model="test-model",
            base_url="https://example.invalid",
            api_key="dummy",
            caller=failing_caller,
        )
        self.assertEqual(results[0].status, "ERROR")
        self.assertIn("Simulated 500 error", results[0].error)


if __name__ == "__main__":
    unittest.main()
