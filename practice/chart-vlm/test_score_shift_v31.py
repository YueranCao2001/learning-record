"""CPU-only synthetic responses. Never read a v31 prediction or generate an image."""
from copy import deepcopy
from hashlib import sha256
from pathlib import Path
import unittest
from unittest.mock import patch

import build_shift_v31 as builder
import score_shift_v31 as s


def reply(q, value, unit=None):
    unit = q["unit"] if unit is None else unit
    if value is None:
        status = "invalid_schema"
    elif unit != q["unit"]:
        status = "wrong_unit"
    else:
        status = "correct" if value == q["expected"] else "wrong_numeric"
    item = dict(status=status, observed=value, observed_unit=unit, answer_correct=value==q["expected"],
                unit_correct=unit==q["unit"] and value is not None)
    return dict(raw=item.copy(), formatted=item)


class ShiftTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # Reuse only the frozen questions. Image identifiers stand in for pixel hashes.
        cls.rows,cls.meta,_ = builder.design()
        for q in cls.rows:
            q["image_sha256"] = sha256(q["image_id"].encode()).hexdigest()
        cls.cells = s.grid(cls.rows)

    def setUp(self):
        self.scores = {m:{q["case_id"]:reply(q,q["expected"]) for q in self.rows} for m in s.MODELS}

    def set_answer(self, role, error, scene=1, position="down", labels=False, model="margin", unit=None):
        q = self.cells[scene,position,labels,role]
        self.scores[model][q["case_id"]] = reply(q, None if error is None else q["expected"]+error, unit)

    def test_signed_subtraction_wrong_equal_bias_and_counts(self):
        self.set_answer("high",5)
        self.set_answer("low",5)
        self.set_answer("diff",1)
        self.set_answer("high",-5,position="center")
        self.set_answer("low",1,position="center")
        self.set_answer("diff",-6,position="center")
        pairs = s.records(self.rows,self.scores)
        a = pairs[0]["margin"]
        self.assertEqual([a[k] for k in ("high_error","low_error","error_delta","manual")],[5,5,0,3])
        self.assertTrue(a["cancellation"] and a["manual_only"])
        self.assertFalse(a["all_three"] or a["both_reads"])
        b = pairs[2]["margin"]
        self.assertEqual((b["manual"],b["error_delta"]),(-3,-6))
        self.assertTrue(b["consistent_wrong"])
        self.assertFalse(b["cancellation"])
        d = s.summarize(pairs)["groups"]["axis"]["all"]
        self.assertEqual(d["models"]["margin"]["manual_correct"],47)
        self.assertEqual(d["models"]["margin"]["both_reads"],46)
        self.assertEqual(d["models"]["margin"]["error_delta"]["absolute_sum"],6)
        self.assertEqual(d["parent_to_margin"]["all_three"]["lost_ids"],[pairs[k]["case_id"] for k in (0,2)])

    def test_invalid_and_wrong_units_do_not_cancel(self):
        for role in ("high","low"):
            self.set_answer(role,1,unit="错误单位")
        self.set_answer("diff",None,position="up")
        pairs = s.records(self.rows,self.scores)
        d = pairs[0]["margin"]
        self.assertIsNone(d["manual"])
        self.assertIsNone(d["high_error"])
        self.assertIsNone(d["error_delta"])
        self.assertFalse(d["cancellation"])
        self.assertEqual(d["wrong_unit"],["high","low"])
        totals = s.counts(pairs)["models"]["margin"]
        self.assertEqual((totals["invalid"],totals["wrong_unit"],totals["invalid_pairs"]),(3,2,2))
        self.assertEqual(totals["error_delta"]["n"],95)
        self.assertEqual(totals["wrong_despite_reads"],1)

    def test_invariance_is_not_accuracy(self):
        for j,pos in enumerate(s.POSITIONS):
            self.set_answer("diff",1,position=pos)
            self.set_answer("high",-1,position=pos)
            self.set_answer("low",-1,position=pos)
            self.set_answer("diff",1+j,scene=2,position=pos)
        self.set_answer("diff",1,scene=3)
        self.set_answer("diff",1,scene=4,model="parent")
        groups = s.summarize(s.records(self.rows,self.scores))["stability"]["axis"]
        d = groups["models"]["margin"]
        self.assertEqual([d[k] for k in ("direct_stable","direct_all_correct","stable_wrong",
                                       "changed_wrong","correctness_flip")],[14,13,1,1,1])
        self.assertEqual(d["both_track_shift"],16)
        self.assertEqual(d["both_reads_all"],15)
        self.assertEqual(d["manual_all_correct"],16)
        changes = groups["parent_to_margin"]["all_three_all"]
        self.assertEqual((changes["gained_ids"],changes["lost_ids"]),([4],[1,2,3]))

    def test_raw_protocol_separate_and_groups(self):
        q = self.rows[0]
        self.scores["margin"][q["case_id"]]["raw"]["status"] = "invalid_json"
        groups = s.summarize(s.records(self.rows,self.scores))["groups"]
        axis = groups["axis"]
        self.assertEqual(axis["all"]["models"]["margin"]["all_three"],48)
        self.assertEqual(axis["all"]["raw_models"]["margin"]["all_three"],47)
        self.assertEqual(axis["all"]["geometries"],8)
        self.assertEqual(axis["tick_step"]["20"]["n"],24)
        self.assertEqual(axis["position"]["up"]["n"],16)
        self.assertEqual(axis["shift"]["-5"]["n"],8)
        self.assertEqual(axis["height_band"]["lower"]["n"],0)
        self.assertEqual(groups["all"]["geometry"]["1"]["n"],12)

    def test_refuse_incomplete_and_changed_questions_or_scores(self):
        for k,v in (("shift",0),("geometry",2),("image_id","other"),("role","diff"),
                    ("question","changed"),("expected",-1),("values",[1,2,3,4,5])):
            rows = deepcopy(self.rows)
            rows[1][k] = v
            with self.subTest(k=k),self.assertRaises(ValueError):
                s.grid(rows)
        with self.assertRaises(ValueError):
            s.grid(self.rows[:-1])
        self.scores["base"][self.rows[0]["case_id"]]["formatted"]["status"] = "wrong_numeric"
        with self.assertRaisesRegex(ValueError,"strict"):
            s.records(self.rows,self.scores)
        self.scores["margin"].popitem()
        with self.assertRaisesRegex(ValueError,"coverage"):
            s.records(self.rows,self.scores)
        with patch.object(s,"DEV_PIN","0"*64),self.assertRaisesRegex(ValueError,"drift"):
            s.models(builder.V30)

    def test_memory_replay_and_layout_drift(self):
        root = Path("synthetic")
        path = root/"data/manifest.jsonl"
        cases = {q["case_id"]:q for q in self.rows}
        adapters = s.models(builder.V30)
        manifest = s.lines(self.rows)
        digest = sha256(manifest).hexdigest()
        meta = dict(self.meta,manifest=digest)
        memory = {path:manifest,root/"data/audit.json":s.encode(meta)}
        original_read, original_sha = Path.read_bytes, s.sha
        def read(p):
            return memory[p] if p in memory else original_read(p)
        def sha(p):
            return sha256(memory[p]).hexdigest() if p in memory else original_sha(p)
        drift = False
        def run(folder,inputs,ref,adapter,source):
            self.assertEqual(folder.parent,root/"runs")
            self.assertEqual(adapters[folder.name],adapter)
            self.assertEqual(source,path)
            layout = dict.fromkeys(inputs,100+int(drift and folder.name=="parent"))
            return self.scores[folder.name],layout,{}
        with patch.object(builder,"build",return_value=(self.rows,meta)),patch.object(s,"sha",side_effect=sha), \
                patch.object(Path,"read_bytes",read),patch.object(s,"MANIFEST_PIN",digest), \
                patch.object(s,"read_cases",return_value=cases),patch.object(s,"read_run",side_effect=run), \
                patch.object(s,"archive") as save:
            first = s.score(root,False)
            blobs = save.call_args.args[1]
            self.assertEqual(set(blobs),{"shift.json","shift.jsonl"})
            self.assertEqual(len(blobs["shift.jsonl"].splitlines()),96)
            self.assertEqual(first,s.score(root,True))
            save.assert_called_with(root/"scores",blobs,True)
            drift = True
            with self.assertRaisesRegex(ValueError,"prompt layout"):
                s.score(root,True)


if __name__=="__main__":
    unittest.main()
