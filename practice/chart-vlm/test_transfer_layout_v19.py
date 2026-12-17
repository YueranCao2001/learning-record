"""Small synthetic inputs only. No transfer scenes built, no GPU required."""
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import transfer_layout_v19 as transfer


def development():
    return dict(candidate="shift", may_check_transfer=True,
                adapters={"shift": {"adapter_config.json": "1"*64, "adapter_model.safetensors": "2"*64}},
                protection={"base": dict(highest=4), "shift": dict(schema=23, highest=4)},
                original={"checks": {"shift": dict(eligible=True,
                                                     changes={k: dict(passed=True) for k in transfer.RULES})}})


def pair_dev():
    d = development()
    d["candidate"] = "pair"
    for subset in (d["adapters"], d["protection"], d["original"]["checks"]):
        subset["pair"] = subset.pop("shift")
    return d


def sample():
    def result(ok):
        return dict(formatted=dict(status="correct" if ok else "wrong_numeric"),
                    raw=dict(status="invalid_json"))
    rows = []
    for i, name in enumerate(("axis", "labels", "probes")):
        for j in (0, 1):
            rows.append(dict(case_id=f"{i}/{j}", task="read" if name=="probes" else "difference",
                             value_labels=name=="labels", outputs={"base": result(j==0), "shift": result(j==1)}))
    return rows


class TransferTests(unittest.TestCase):
    def test_closed_before_design(self):
        with TemporaryDirectory() as tmp, patch.object(transfer, "design") as design:
            root = Path(tmp)
            (root/"scores").mkdir()
            d = development()
            d["may_check_transfer"] = False
            (root/"scores/dev.json").write_bytes(transfer.encode(d))
            with self.assertRaisesRegex(ValueError, "locked"):
                transfer.panel(root, Path("unused"))
            design.assert_not_called()
            self.assertFalse((root/"transfer").exists())

    def test_v20_requires_its_own_replay(self):
        with TemporaryDirectory() as tmp, patch.object(transfer, "design") as design:
            root = Path(tmp)/"pair-v20"
            (root/"scores").mkdir(parents=True)
            (root/"scores/dev.json").write_bytes(transfer.encode(pair_dev()))
            with self.assertRaisesRegex(ValueError, "locked"):
                transfer.panel(root)
            replay = Mock(side_effect=ValueError("training mismatch"))
            with patch.dict("sys.modules", {"train_pair_v20": SimpleNamespace(development=replay)}):
                with self.assertRaisesRegex(ValueError, "training mismatch"):
                    transfer.panel(root, arm="pair")
            replay.assert_called_once_with(root, True)
            design.assert_not_called()
            self.assertFalse((root/"transfer").exists())

    def test_v20_finds_completed_v19_only(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)/"pair-v20"
            a = root.parent/"layout-v19"
            b = root.parent/"layout-v19-run"
            for folder in (a, b):
                (folder/"scores").mkdir(parents=True)
            with self.assertRaises(ValueError):
                transfer.previous_root(root)
            (b/"scores/dev.json").write_bytes(b"{}")
            self.assertEqual(transfer.previous_root(root), b)
            (a/"scores/dev.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                transfer.previous_root(root)

    def test_every_requirement(self):
        self.assertEqual(transfer.authorize(development()), development()["adapters"]["shift"])
        for key, value in (("candidate", "repeat"), ("may_check_transfer", 1)):
            with self.assertRaises(ValueError):
                transfer.authorize({**development(), key: value})
        for field, value in (("schema", 22), ("highest", 3)):
            d = development()
            d["protection"]["shift"][field] = value
            with self.assertRaises(ValueError):
                transfer.authorize(d)
        for name in transfer.RULES:
            d = development()
            d["original"]["checks"]["shift"]["changes"][name]["passed"] = False
            with self.assertRaises(ValueError):
                transfer.authorize(d)
        d = development()
        d["adapters"]["shift"]["adapter_config.json"] = "bad"
        with self.assertRaises(ValueError):
            transfer.authorize(d)

    def test_history_and_distractors(self):
        old = dict(tick_step=10, triplet=[45, 42, 38], values=[11, 42, 45, 70, 38])
        prior = [dict(values=[30, 5, 10, 33, 26], task="read"), dict(operands=[35, 28])]
        blocked = transfer.cooccurrences(prior) | transfer.historical_pairs(prior)
        seen = {tuple(old["values"])}
        def options():
            return transfer.replacements(old, (2, 1, 4), blocked, seen, {(28, 25)}, Random(920))
        choices = options()
        self.assertTrue(choices)
        self.assertEqual(choices, options())
        self.assertEqual(choices[0][0], 0)
        for _, values, pairs in choices:
            self.assertFalse(blocked & pairs)
            self.assertTrue(all(v != w for v,w in zip(values, old["values"])))
            self.assertEqual(transfer.rank_order(dict(values=values)), transfer.rank_order(old))
            self.assertEqual((values[2]-values[1], values[1]-values[4]), (3, 4))
            self.assertTrue(all(values[k]%10 for k in (2, 1, 4)))
        seen.add(tuple(choices[0][1]))
        self.assertNotIn(choices[0], options())

    def test_inter_scene_pair_exclusion(self):
        a = (0, [1], {(20, 17)})
        b = (0, [2], {(28, 14)})
        c = (1, [3], {(20, 17), (17, 14)})
        self.assertEqual(transfer.assign({1: [a, b], 2: [c]}), {1: [2], 2: [3]})
        self.assertIsNone(transfer.assign({1: [a], 2: [c]}))

    def test_separate_vetoes_no_compensation(self):
        sizes = dict(axis=2, labels=2, probes=2)
        report = transfer.summarize(sample(), sizes=sizes)
        self.assertTrue(report["may_check_reload"])
        self.assertEqual(report["metrics"]["axis"]["formatted"]["changes"]["lost_ids"], ["0/0"])
        for i, name in enumerate(sizes):
            rows = sample()
            rows[2*i+1]["outputs"]["shift"]["formatted"]["status"] = "wrong_unit"
            rows[(2*i+2)%6]["outputs"]["shift"]["formatted"]["status"] = "correct"
            report = transfer.summarize(rows, sizes=sizes)
            self.assertFalse(report["may_check_reload"])
            self.assertFalse(report["transfer_checks"][name])
        with self.assertRaises(ValueError):
            transfer.summarize(sample())
        with self.assertRaises(ValueError):
            transfer.summarize(sample()[:-1]+sample()[:1], sizes=sizes)

    def test_stage_order(self):
        with self.assertRaisesRegex(ValueError, "transfer failed"):
            transfer.reload_check(Path("."), {"may_check_reload": False}, True)
        with self.assertRaisesRegex(ValueError, "reload failed"):
            transfer.regression(Path("."), {"may_check_regression": False}, True)


if __name__ == "__main__":
    unittest.main()
