"""Metadata validation tests for CITATION.cff, default config, and Colab notebook."""

from __future__ import annotations

import ast
import json
import unittest
from pathlib import Path

import yaml

from hcgcn.config import load_config

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestMetadataAndNotebook(unittest.TestCase):
    def test_citation_cff_valid(self) -> None:
        path = REPO_ROOT / "CITATION.cff"
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertEqual(data["cff-version"], "1.2.0")
        self.assertEqual(data["license"], "Apache-2.0")
        self.assertEqual(data["doi"], "10.3390/ai7080276")
        self.assertEqual(len(data["authors"]), 5)
        self.assertEqual(
            data["authors"][0]["orcid"],
            "https://orcid.org/0009-0006-0365-4589",
        )
        pref = data["preferred-citation"]
        self.assertEqual(pref["volume"], 7)
        self.assertEqual(pref["issue"], 8)
        self.assertEqual(str(pref["pages"]), "276")
        self.assertEqual(str(pref["date-published"]), "2026-07-23")

    def test_default_yaml_matches_paper_values(self) -> None:
        cfg = load_config(REPO_ROOT / "configs" / "default.yaml")
        self.assertEqual(cfg.model.num_layers, 3)
        self.assertAlmostEqual(cfg.loss.tau, 0.15)
        self.assertAlmostEqual(cfg.loss.gamma, 1.5)
        self.assertAlmostEqual(cfg.loss.alpha_gravity, 0.1)
        self.assertAlmostEqual(cfg.loss.delta, 1e-3)
        self.assertEqual(cfg.loss.warmup_steps, 1500)
        self.assertAlmostEqual(cfg.training.lr, 1e-3)
        self.assertEqual(cfg.training.seed, 2026)

    def test_notebook_json_and_ast_syntax(self) -> None:
        nb_path = REPO_ROOT / "notebooks" / "hcgcn_colab.ipynb"
        nb = json.loads(nb_path.read_text(encoding="utf-8"))
        self.assertEqual(nb["nbformat"], 4)
        self.assertGreater(len(nb["cells"]), 0)

        for idx, cell in enumerate(nb["cells"]):
            if cell["cell_type"] == "code":
                self.assertEqual(cell.get("outputs", []), [], f"Cell {idx} has saved outputs.")
                self.assertIsNone(cell.get("execution_count"), f"Cell {idx} has execution_count.")
                src_lines = [
                    line for line in cell["source"] if not line.lstrip().startswith(("!", "%"))
                ]
                ast.parse("".join(src_lines), filename=f"hcgcn_colab.ipynb:cell_{idx}")


if __name__ == "__main__":
    unittest.main()
