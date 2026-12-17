"""Synthetic training-set fit and online log checks. No model or run directory required."""
import unittest

import fit_teacher_v29 as f


def item(i,expected,answers):
    outputs = {}
    for name,value in zip(f.ARMS,answers,strict=True):
        status = "correct" if value==expected else "wrong_answer"
        outputs[name] = dict(formatted=dict(status=status,observed=value,unit_correct=True))
    return dict(case_id=str(i),expected=expected,outputs=outputs)


def records():
    ids = [str(i) for i in range(48)]
    eligible = set(ids[12:])
    runs = {}
    for name in f.TRIALS:
        logs,alignment = [],[]
        for i,k in enumerate(reversed(ids),1):
            logs.append(dict(step=i,case_id=k,gradient_norm_before_clip=1.1 if i%2 else .9))
            entry = dict(case_id=k,ce=i/100,active=name=="align" and k in eligible)
            if k in eligible:
                delta = (0.,-.125,.0625)[i%3] if name=="align" else 0.
                entry["distance"] = .5+delta
            alignment.append(entry)
        runs[name] = dict(alignment=alignment,step_logs=logs)
    return runs,ids,eligible


class FitTests(unittest.TestCase):
    def test_errors_and_signed_histogram(self):
        rows = [item(1,90,(80,90,90)),item(2,90,(90,90,91)),item(3,10,(10,1,10)),
                item(4,10,(10,None,10)),item(5,20,(30,30,20))]
        summary = f.fixed(rows)
        plain = summary["models"]["plain"]
        self.assertEqual(plain,dict(correct=2,later_digit=1,first_digit=1,invalid_or_wrong_unit=1,
                                   signed_error={"-9":1,"0":2,"10":1}))
        self.assertEqual(summary["comparisons"]["plain_to_align"]["gained_ids"],["3","4","5"])
        self.assertEqual(summary["comparisons"]["parent_to_align"]["lost_ids"],["2"])
        self.assertEqual(summary["comparisons"]["parent_to_plain"]["net"],-1)

    def test_unit_boolean_and_sign(self):
        for v,unit in ((True,True),("10",True),(10,False)):
            info = f.classify(10,dict(status="incorrect",unit_correct=unit,observed=v))
            self.assertEqual(info,dict(kind="invalid_or_wrong_unit",error=None))
        self.assertEqual(f.classify(10,dict(status="incorrect",unit_correct=True,observed=-10)),
                         dict(kind="first_digit",error=-20))
        with self.assertRaisesRegex(ValueError,"strict score"):
            f.classify(10,dict(status="correct",unit_correct=False,observed=10))

    def test_pair_in_training_order(self):
        pairs = f.steps(*records())
        self.assertEqual(pairs["47"]["step"],1)
        self.assertEqual(pairs["47"]["distance_delta"],-.125)
        self.assertNotIn("distance_delta",pairs["0"])
        report = f.online(pairs)
        epoch = report["epoch"]
        self.assertEqual(epoch["n"],48)
        self.assertEqual(epoch["models"]["align"]["above_clip"],24)
        self.assertAlmostEqual(epoch["models"]["align"]["mean_gradient"],1.)
        self.assertAlmostEqual(epoch["models"]["plain"]["mean_ce"],.245)
        self.assertEqual(epoch["paired_distance"],dict(n=36,lower=12,same=12,higher=12,
                                                        mean_delta=-.0625/3))
        self.assertEqual([(v["first"],v["last"]) for v in report["blocks"]],
                         [(1,12),(13,24),(25,36),(37,48)])
        last = report["blocks"][-1]
        self.assertIsNone(last["paired_distance"]["mean_delta"])
        self.assertIsNone(last["models"]["align"]["mean_distance"])

    def test_reject_unpaired_or_changed_records(self):
        for failure in ("order","missing","gradient","teacher","active"):
            runs,ids,eligible = records()
            arm = runs["align"]
            if failure=="order":
                for field in ("alignment","step_logs"):
                    arm[field][0]["case_id"] = "46"
            elif failure=="missing":
                arm["alignment"].pop()
            elif failure=="gradient":
                arm["step_logs"][1]["gradient_norm_before_clip"] = float("nan")
            elif failure=="teacher":
                arm["alignment"][0].pop("distance")
            else:
                runs["plain"]["alignment"][0]["active"] = True
            with self.subTest(failure=failure),self.assertRaises(ValueError):
                f.steps(runs,ids,eligible)


if __name__=="__main__":
    unittest.main()
