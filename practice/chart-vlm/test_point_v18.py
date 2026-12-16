"""Offline checks for supervision assignment, no history overlap and the candidate rule."""
from collections import Counter
from copy import deepcopy
from random import Random
import unittest
from unittest.mock import patch

import train_point_v18 as training
from build_point_v18 import ARMS, SEED, design, validate, read, history, all_pairs, panel


class DataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.arms,cls.stats = design()

    def test_history_and_partition(self):
        prior = [q for f in history() for q in read(f)]
        known = panel.historical_pairs(prior)
        known.update(*(all_pairs(s) for s in {tuple(q["values"]) for q in prior if "values" in q}))
        train,probe = [self.arms[k] for k in ("difference","probe")]
        targets = {tuple(q["operands"]) for q in train+probe if q["task"]=="difference"}
        self.assertEqual(len(targets),96)
        self.assertFalse(known & targets)
        self.assertEqual(self.stats["prior_cooccurrences"],len(known))
        self.assertFalse({q["question"] for q in self.arms["point"]} &
                         {q["question"] for q in probe if q["role"]==q["moving"]})

    def test_residues_by_offset(self):
        for off in (0,1,5):
            rows = [q for q in self.arms["probe"] if q["role"]=="diff" and q["offset"]==off]
            counts = Counter(tuple(x%4 for x in r["operands"]) for r in rows)
            self.assertEqual(counts,{(i,j):1 for i in range(4) for j in range(4)})
            self.assertEqual(Counter((r["chart_type"],r["moving"],r["high_rank"]) for r in rows),
                             {(c,m,n):1 for c in ("bar","line") for m in ("high","low") for n in range(1,5)})

    def test_corruptions(self):
        for name,key,value in (("probe","gap",0),("point","role","other"),
                               ("difference","high_rank",10),("point","image_path","x")):
            data = deepcopy(self.arms)
            data[name][0][key] = value
            with self.assertRaises(ValueError):
                validate(data)

    def test_update_lengths(self):
        data = deepcopy(self.arms)
        order = list(range(64))
        Random(SEED).shuffle(order)
        logs = {}
        for arm in ARMS:
            steps = []
            for n,i in enumerate(order,1):
                q = data[arm][i]
                q["image_sha256"] = "fixture"+str(i)
                steps.append(dict(step=n,case_id=q["case_id"],supervised_tokens=16+len(str(q["expected"]))))
            logs[arm] = dict(step_logs=steps,supervised_tokens=sum(s["supervised_tokens"] for s in steps))
        training.compare(logs,data)
        self.assertEqual(logs["point"]["supervised_tokens"]-logs["difference"]["supervised_tokens"],20)
        logs["point"]["step_logs"][0]["supervised_tokens"] += 1
        logs["point"]["step_logs"][1]["supervised_tokens"] -= 1
        with self.assertRaisesRegex(ValueError,"response length"):
            training.compare(logs,data)

    def test_candidate_key(self):
        hits = []
        def evaluate(paths,adapters,settings):
            self.assertEqual(set(adapters),set(paths)-{"base"})
            self.assertEqual(adapters["point"],"point")
            hits.append(set(paths))
            return dict(selected="difference" if "difference" in paths else None,
                        original=dict(checks={a:dict(changes={}) for a in ARMS})),b""
        with patch.object(training,"inputs",return_value=({"artifact_sha256":"local"},{},{})), \
             patch.object(training,"receipt",side_effect=lambda root,k,replay:dict(artifact_sha256=k)), \
             patch.object(training,"compare"),patch.object(training,"archive"), \
             patch.object(training,"load",return_value={"sources":{}}),patch.object(training,"sha",return_value="id"), \
             patch.object(training,"screen",side_effect=evaluate),patch("builtins.print"):
            report = training.development(training.P,True)
        self.assertEqual(hits,[{"base","local","difference","point"},{"base","point"}])
        self.assertEqual(report["candidate"],"point")
        self.assertFalse(report["may_check_transfer"])


if __name__=="__main__":
    unittest.main()
