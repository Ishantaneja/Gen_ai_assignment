"""Lightweight repository verification tests (stdlib-only, no GPU or downloads needed)."""
import json
import py_compile
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CAPSTONE = ROOT / "capstone_study_tip_generator"
sys.path.insert(0, str(CAPSTONE))

import score_summary  # noqa: E402


class TestRepoIntegrity(unittest.TestCase):
    def test_all_python_files_compile(self):
        py_files = [
            p for p in ROOT.rglob("*.py")
            if ".venv" not in p.parts and "__pycache__" not in p.parts
        ]
        self.assertGreaterEqual(len(py_files), 8)
        for path in py_files:
            with self.subTest(path=path.relative_to(ROOT)):
                py_compile.compile(str(path), doraise=True)

    def test_capstone_dataset_and_scores_consistency(self):
        with open(CAPSTONE / "data" / "train.json", encoding="utf-8") as f:
            train = json.load(f)
        with open(CAPSTONE / "data" / "heldout.json", encoding="utf-8") as f:
            heldout = json.load(f)
        with open(CAPSTONE / "data" / "scores.json", encoding="utf-8") as f:
            scores = json.load(f)
        with open(CAPSTONE / "lab_outputs" / "outputs.json", encoding="utf-8") as f:
            outputs = json.load(f)

        self.assertEqual(len(train), 40)
        self.assertEqual(len(heldout), 12)
        train_topics = {t.strip().lower() for t, _ in train}
        heldout_topics = {h.strip().lower() for h in heldout}
        self.assertFalse(train_topics & heldout_topics, "Train and heldout topics must not overlap")

        self.assertEqual(set(heldout), set(scores))
        self.assertEqual({r["topic"] for r in outputs}, set(heldout))

        for topic, entry in scores.items():
            for model in ("base", "adapted"):
                r, d, u, note = entry[model]
                for score in (r, d, u):
                    self.assertIn(score, (0, 1, 2), f"Invalid score for {topic}/{model}")
                self.assertTrue(isinstance(note, str) and note.strip())

    def test_score_summary_matches_saved_eval(self):
        generated = score_summary.summarize_scores(
            CAPSTONE / "lab_outputs" / "outputs.json",
            CAPSTONE / "data" / "scores.json",
        )
        saved = (CAPSTONE / "lab_outputs" / "eval_summary.md").read_text(encoding="utf-8")
        self.assertEqual(generated.strip(), saved.strip())

    def test_saved_lab_output_jsons_are_valid(self):
        json_files = [
            ROOT / "lab1_vae" / "lab_outputs" / "results.json",
            ROOT / "lab2_gan" / "lab_outputs" / "results.json",
            ROOT / "lab3_gpt2" / "lab_outputs" / "outputs.json",
            ROOT / "lab4_stable_diffusion" / "lab_outputs" / "results.json",
            CAPSTONE / "lab_outputs" / "outputs.json",
            CAPSTONE / "lab_outputs" / "train_log.json",
            CAPSTONE / "lab_outputs" / "demo_checks.json",
        ]
        for path in json_files:
            with self.subTest(path=path.relative_to(ROOT)):
                with open(path, encoding="utf-8") as f:
                    data = json.load(f)
                self.assertTrue(data)


if __name__ == "__main__":
    unittest.main()
