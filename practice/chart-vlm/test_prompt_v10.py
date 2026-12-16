"""Counterexamples for prompt pairing and aggregate decisions. No model required."""
from collections import Counter
from copy import deepcopy
import json
import unittest

from build_prompt_v10 import design
from score_prompt_v10 import ARMS, decision, inputs, pair, parse, stats, summarize, triples


class PromptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases, _, _ = inputs()
        cls.predictions = {k:dict(output=json.dumps(dict(answer=c["expected"], unit=c["unit"])))
                           for k,c in cls.cases.items()}
        scores = parse(cls.cases, cls.predictions)
        cls.scores = {arm:scores for arm in ARMS}
        cls.tokens = dict.fromkeys(cls.cases, 450)
        cls.rows = pair(cls.cases, cls.scores, cls.tokens)

    def test_question_and_geometry_are_controlled(self):
        first = Counter()
        prompts = {}
        for i, r in enumerate(design()):
            group = r["scene"],r["condition"]
            self.assertEqual(prompts.setdefault(group, r["question"]),r["question"])
            self.assertFalse(any(c.isdigit() for c in r["question"]))
            self.assertEqual([r["values"][p] for p in r["indices"]], r["operands"])
            self.assertEqual(r["operands"][0]-r["operands"][1], r["expected"])
            if i%2 == 0:
                first[r["batch"],r["value_labels"],r["tick_step"],r["condition"]] += 1
        self.assertEqual(len(prompts), 16)
        self.assertEqual(len(first), 16)
        self.assertEqual(set(first.values()), {6})

    def test_bad_order_and_pair(self):
        with self.assertRaises(ValueError):
            parse(self.cases, dict(reversed(list(self.predictions.items()))))
        key = next(iter(self.cases))
        for change in (dict(expected=1000), dict(image_sha256="different"), dict(unit="wrong")):
            with self.assertRaises(ValueError):
                pair(self.cases | {key:self.cases[key] | change}, self.scores, self.tokens)
        with self.assertRaises(ValueError):
            pair({k:c for k,c in self.cases.items() if k != key}, self.scores, self.tokens)

    def test_opposite_movements_and_raw_type(self):
        ids = list(self.cases)
        keys = [k for k in ids if k.endswith("-a-compare")]
        k, q = keys[0], keys[1].replace("-compare","-subtract")
        answers = self.predictions | {k:dict(output="{}"),q:dict(output='{"answer": 5, "unit": "wrong"}')}
        label = next(k for k in ids if k.endswith("-b-compare"))
        case = self.cases[label]
        answers[label] = dict(output=json.dumps(dict(answer=str(case["expected"]),unit=case["unit"])))
        scores = self.scores | {"local":parse(self.cases, answers)}
        s = summarize(pair(self.cases,scores,self.tokens),"local")
        self.assertEqual(s["views"]["axis"]["moves"], dict(n=48,kept=46,gained=1,lost=1,missed=0))
        self.assertEqual(s["views"]["axis"]["subtract"]["unit_exact"],47)
        self.assertEqual(s["views"]["labels"]["compare"]["raw_valid"],47)
        self.assertEqual(s["views"]["labels"]["compare"]["correct"],48)
        self.assertFalse(s["pooled"]["qualifies"])
        self.assertEqual(s["triples"]["axis"]["missed"],1)

    def test_views_cannot_compensate_for_each_other(self):
        for a,b,ok in [(0,0,False),(1,0,True),(0,1,True),(1,1,True),(-1,9,False),(9,-1,False)]:
            self.assertEqual(decision(dict(axis=dict(net=a),labels=dict(net=b)))["qualifies"],ok)

    def test_followup_reuses_the_two_original_answers(self):
        from audit_naming_v10 import design as followup

        names = followup()
        self.assertEqual(Counter((c["label_set"],c["condition"]) for c in names),
                         {("original","values"):12, ("renamed","compare"):12,
                          ("renamed","subtract"):12, ("renamed","values"):12})
        for c in names:
            ref = self.cases[c["image_id"]+"-compare"]
            self.assertEqual(ref["scene"],8)
            for k in ("expected","unit","indices","values","operands","value_labels","color"):
                self.assertEqual(ref[k],c[k])
            a,b = c["operand_labels"]
            self.assertLess(c["question"].index(a),c["question"].index(b))
            self.assertEqual(c["label_set"] == "original",c["operand_labels"] == ref["operand_labels"])

    def test_sign_correction_does_not_imply_correct_magnitude(self):
        from audit_naming_v10 import metric

        rows = deepcopy(self.rows)
        items = [r["local"]["compare"] for r in rows[:3]]
        items[0].update(observed=-2,correct=False,value_exact=False)
        items[1].update(observed=10,correct=False,value_exact=False)
        stats = metric(items)
        self.assertEqual((stats["n"],stats["negative"],stats["correct"]),(3,1,1))

    def test_stability_is_separate(self):
        rows = deepcopy(self.rows)
        rows[0]["local"]["compare"]["correct"] = False
        s = summarize(rows,"local")
        self.assertTrue(s["pooled"]["qualifies"])
        self.assertFalse(s["by_batch"]["B"]["qualifies"])
        self.assertEqual([k for k,x in s["omit_scene"].items() if not x["qualifies"]],["1"])
        self.assertEqual(s["triples"]["axis"]["gained"],1)
        self.assertEqual(stats(rows,"base")["net"],0)
        with self.assertRaises(ValueError):
            triples(rows[1:],"local")


if __name__ == "__main__":
    unittest.main()
