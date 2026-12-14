"""Offline checks on the prefix protocol, paired records and post hoc controls."""

import unittest

from cross_prefix_spacing import ADDITIONAL, ORDER, TOKENS, panel, score as score_space
from run_prefix_dev import DAY, MODELS, PREFIXES, load_json, read_cases
from score_prefix_dev import TOKEN_IDS, score
from trace_prefix_tokens import compare_tokens, changed


ARCHIVE = DAY / "v3-prefix"


class PrefixStudy(unittest.TestCase):
    def test_prefixes_do_not_supply_a_value(self):
        for text in (PREFIXES | ADDITIONAL).values():
            self.assertNotRegex(text, "[0-9]")
            self.assertRegex(text, r'"answer": ?$')
            self.assertNotIn("unit", text)
        self.assertEqual(PREFIXES["compact"] + " ", ADDITIONAL["compact_space"])
        self.assertEqual(ADDITIONAL["multiline_tight"] + " ", PREFIXES["multiline"])
        self.assertEqual(TOKENS["compact_space"][-1], TOKEN_IDS["multiline"][-1])
        self.assertEqual(TOKEN_IDS["fenced"][-len(TOKEN_IDS["multiline"]):], TOKEN_IDS["multiline"])

    def test_same_visible_text_need_not_mean_same_tokens(self):
        first = compare_tokens([100, 200, 300], [100, 201, 301], 2)
        self.assertFalse(first["same_prefix_ids"])
        last = compare_tokens([100, 200, 300], [100, 200, 301], 2)
        self.assertTrue(last["same_prefix_ids"])
        self.assertEqual(last["free_token"], 300)
        with self.assertRaises(ValueError):
            compare_tokens([1], [1], 1)

    def test_four_scenes_in_spacing_experiment(self):
        subset, _ = panel()
        self.assertFalse(any(r["value_labels"] for r in subset.values()))
        self.assertEqual(len({r["image_sha256"] for r in subset.values()}), 16)
        self.assertEqual(len(subset), 32)

    def test_free_baselines_are_the_previous_runs(self):
        old = load_json(DAY / "v3-point-train/scores/selection.json")["points"]["runs"]
        for model in MODELS:
            report = load_json(ARCHIVE / "scores" / f"{model}.json")["modes"]["free"]
            for group in ("all", "axis", "labelled"):
                reference = old[model]["questions"][group]
                self.assertEqual(report[group]["difference"]["strict_correct"], reference["direct_correct"])
                self.assertEqual(report[group]["read"]["strict_correct"], reference["probe_correct"])
                self.assertEqual(report[group]["both_probes_correct"], reference["both_probes_correct"])

    def test_replay(self):
        for name, data in score(ARCHIVE).items():
            self.assertEqual((ARCHIVE / "scores" / name).read_bytes(), data, name)
        for name, data in score_space(ARCHIVE).items():
            self.assertEqual((ARCHIVE / "space" / name).read_bytes(), data, name)

    def test_flip_accounting(self):
        for model in MODELS:
            report = load_json(ARCHIVE / "scores" / f"{model}.json")
            for key, diff in report["strict_changes"].items():
                a, b = key.split("_to_")
                for task, changes in diff.items():
                    total = lambda mode: report["modes"][mode]["all"][task]["strict_correct"]
                    self.assertEqual(total(b) - total(a), len(changes["gains"]) - len(changes["losses"]))
                    self.assertFalse(set(changes["gains"]) & set(changes["losses"]))

    def test_spacing_reuses_all_common_rows(self):
        shared = read_cases(ARCHIVE / "space/paired.jsonl")
        self.assertEqual(list(shared), list(panel()[0]))
        for name in MODELS:
            primary = read_cases(ARCHIVE / f"scores/{name}-read.jsonl")
            for key, row in shared.items():
                self.assertEqual(tuple(row["outputs"][name]), ORDER)
                for mode in ("compact", "multiline"):
                    a, b = row["outputs"][name][mode], primary[key]["outputs"][mode]
                    self.assertEqual((a["answer"], a["unit"], a["strict"]),
                                     (b["answer"], b["unit"], b["strict"] == "correct"))

    def test_extension_only_adds_missing_questions(self):
        from complete_prefix_panel import summary
        from run_prefix_dev import references

        cases, probes, _ = references()
        subset, _ = panel()
        unseen = (cases.keys() | probes.keys()) - subset.keys()
        self.assertEqual(len(unseen), 64)
        self.assertEqual(len(unseen & cases.keys()), 32)
        self.assertTrue(all(probes[k]["value_labels"] for k in unseen - cases.keys()))
        for name in MODELS:
            complete = read_cases(ARCHIVE / f"complete/{name}/predictions.jsonl")
            earlier = read_cases(ARCHIVE / f"space/{name}/compact_space/predictions.jsonl")
            self.assertEqual(list(complete), list(cases | probes))
            self.assertEqual({k: complete[k] for k in subset}, earlier)
        self.assertEqual((ARCHIVE / "complete/summary.json").read_bytes(), summary(ARCHIVE))

    def test_reported_axis_intersections_and_cancelling_errors(self):
        """Regression check for section 19. A derived difference never replaces the direct score."""
        from prefix_metrics import evaluate
        from run_prefix_dev import FREE, references

        cases, probes, _ = references()
        axis = {k for k in cases if not cases[k]["value_labels"]}
        self.assertEqual(len(axis), 16)
        for name in MODELS:
            for folder in (FREE[name], ARCHIVE / "complete" / name):
                free = folder == FREE[name]
                rows, _ = evaluate(folder, cases, probes)
                direct, both, derived = set(), set(), set()
                for key in axis:
                    a, b = rows[key + "-high"], rows[key + "-low"]
                    if rows[key]["strict"] == "correct":
                        direct.add(key)
                    if a["strict"] == b["strict"] == "correct":
                        both.add(key)
                    if (a["unit"] == b["unit"] == cases[key]["unit"]
                            and type(a["answer"]) is int and type(b["answer"]) is int
                            and a["answer"] - b["answer"] == cases[key]["expected"]):
                        derived.add(key)
                self.assertEqual(direct, {"point-dev-05-10", "point-dev-05-11"})
                self.assertEqual(both, set() if free else {
                    "point-dev-05-00", "point-dev-07-10", "point-dev-07-11"})
                self.assertTrue(direct.isdisjoint(both))
                self.assertEqual(derived - both, {"point-dev-05-00", "point-dev-05-01"} if free else set())
                self.assertTrue(both <= derived)

    def test_trace_uses_all_base_changes(self):
        selected, _, _ = changed(ARCHIVE)
        trace = load_json(ARCHIVE / "trace.json")
        self.assertEqual([r["case_id"] for r in trace["rows"]], list(selected))
        for row in trace["rows"]:
            self.assertEqual(row["prefilled"][:len(trace["prefix_ids"])], trace["prefix_ids"])
            result = compare_tokens(row["free"], row["prefilled"], len(trace["prefix_ids"]))
            self.assertTrue(all(row[k] == v for k, v in result.items()))


if __name__ == "__main__":
    unittest.main()
