"""Counterfactual and archive tests for the v6 loss comparison."""
from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import unittest

from score_mask_v6 import DAY, match, inputs, verify_training, score, load, read
from score_transfer_v6 import DATA, read_cases, parse, groups, summarize, check_transfer


class TrainingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = DAY/"mask-v6"
        cls.records = verify_training(cls.root,True)[0]
        cls.data = inputs()[2]

    def test_order_is_a_control(self):
        copied = deepcopy(self.records)
        logs = copied["full"]["step_logs"]
        logs[0],logs[1] = logs[1],logs[0]
        with self.assertRaisesRegex(ValueError,"order mismatch"):
            match(copied,self.data)

    def test_rehearsal_must_keep_token_coverage(self):
        copied = deepcopy(self.records)
        copied["rehearsed"]["step_logs"][0]["supervised_tokens"] -= 1
        with self.assertRaisesRegex(ValueError,"unmatched supervision"):
            match(copied,self.data)

    def test_reject_optimizer_drift(self):
        copied = deepcopy(self.records)
        copied["full"]["optimizer"]["lr"] *= 0.5
        with self.assertRaisesRegex(ValueError,"training setup"):
            match(copied,self.data)

    def test_decision_is_independent_of_posthoc_comparison(self):
        from audit_mask_v6 import analyze
        from build_short_contrast import sha
        decision = self.root/"scores/transfer.json"
        before = sha(decision)
        with redirect_stdout(StringIO()):
            audit = analyze(self.root,True)
        self.assertEqual(before,sha(decision))
        self.assertEqual(audit["decision_sha256"],before)
        self.assertEqual(load(decision)["transfer_checks"],dict(axis=False,labels=True,probes=True))
        self.assertFalse(load(decision)["may_check_regression"])
        self.assertEqual(len(read(self.root/"post/paired.jsonl")),72)

    def test_dev_replay(self):
        with redirect_stdout(StringIO()):
            result = score(self.root,True)
        self.assertTrue(result["terminal_eligible"])
        self.assertEqual(result["training"]["anchor"]["short"]["steps"],128)
        self.assertEqual(result["training"]["full"]["other"]["tokens"],1283)
        history = load(self.root/"scores/history.json")
        self.assertEqual([r["strict"]["all"] for r in history["scores"].values()],[39,35,36])
        self.assertEqual(len(read(self.root/"scores/history.jsonl")),80)


class PanelTests(unittest.TestCase):
    def setUp(self):
        self.main = read_cases(DATA/"manifest.jsonl")
        self.probes = read_cases(DATA/"probes.jsonl")
        self.rows = self.main | self.probes
        self.groups = groups(self.main,self.probes)
        self.out = {k:{"output":json.dumps(dict(answer=r["expected"],unit=r["unit"]))}
                    for k,r in self.rows.items()}

    def report(self):
        return summarize(self.main,self.groups,parse(self.rows,self.out))

    def test_exact(self):
        metrics = self.report()
        self.assertEqual(metrics["difference"]["joint"],24)
        self.assertEqual(metrics["annotation_pairs"]["both_correct"],12)

    def test_probe_errors_cannot_be_cancelled(self):
        key = next(iter(self.main))
        for suffix in ("-high","-low"):
            row = self.rows[key+suffix]
            self.out[key+suffix]["output"] = json.dumps(dict(answer=row["expected"]+1,unit=row["unit"]))
        metrics = self.report()
        self.assertEqual(metrics["difference"]["cancellation"],1)
        self.assertEqual(metrics["difference"]["joint"],23)
        self.assertEqual(metrics["probes"]["strict"],46)

    def test_direct_error_not_repaired_by_probes(self):
        self.out[next(iter(self.main))]["output"] = "bad"
        result = self.report()["difference"]
        self.assertEqual(result["strict"],23)
        self.assertEqual(result["direct_wrong_both_read_exact"],1)
        self.assertEqual(result["program_correct"],24)

    def test_order_and_coverage(self):
        self.out.pop(next(iter(self.main)))
        with self.assertRaisesRegex(ValueError,"unexpected predictions"):
            self.report()

    def test_separate_diagnostic_veto(self):
        base = self.report()
        alternate = deepcopy(base)
        alternate["axis"]["strict"] -= 1
        self.assertEqual(check_transfer(dict(base=base,rehearsed=alternate)),
                         {"axis":False,"labels":True,"probes":True})


if __name__=="__main__":
    unittest.main()
