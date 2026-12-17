"""Test follow-up contrasts without loading any model or reading archived predictions."""
from copy import deepcopy
import unittest

from alternate_palette_v28 import ALT, changed
from audit_palette_v28 import statistics
from controls_palette_v28 import questions, supply
from four_palette_v28 import compare
from score_controls_v28 import compare_rows, number
from test_audit_palette_v28 import fixture, output, wrong


class Controls(unittest.TestCase):
    def test_alt_manifest_changes_two_fields_only(self):
        rows = fixture()
        for q in rows:
            q["image_path"] = q["image_sha256"]+".png"
        hashes = {q["image_path"]:"alt-"+q["image_sha256"] for q in rows}
        newer = changed(rows,hashes)
        for a,b in zip(rows,newer,strict=True):
            self.assertEqual(b,dict(a,color=ALT[a["view"]],image_sha256="alt-"+a["image_sha256"]))
        hashes[rows[0]["image_path"]] = rows[0]["image_sha256"]
        with self.assertRaises(ValueError):
            changed(rows,hashes)

    def test_one_change_in_correctness_and_one_change_between_wrong_answers(self):
        first = fixture()
        wrong(first[6],17)
        wrong(first[9],17)
        second = deepcopy(first)
        wrong(second[0],19)
        wrong(second[6],15)
        a,b = (statistics(r,("parent",))["scenes"] for r in (first,second))
        report = compare(a,b)
        self.assertEqual(report["hit_histogram"],[1,0,0,1,22])
        self.assertEqual(report["flip_ids"],[1])
        self.assertEqual(report["changed_ids"],[1,2])
        b[0]["unit"] = "wrong"
        with self.assertRaises(ValueError):
            compare(a,b)

    def test_control_reuses_equal_prompts_and_keeps_original_target(self):
        rows = fixture()
        wrong(rows[1],51)
        scenes = statistics(rows,("parent",))["scenes"]
        visual,text,links = questions(rows,scenes)
        self.assertEqual((len(visual),len(text),len(links)),(49,48,48))
        self.assertNotEqual(links[0]["given"],links[0]["from_reads"])
        self.assertEqual(links[1]["given"],links[1]["from_reads"])
        self.assertEqual(visual[0]["question"],text[0]["question"])
        self.assertIn("51",visual[1]["question"])
        self.assertEqual(visual[1]["expected"],20)
        self.assertTrue(visual[1]["question"].endswith(rows[0]["question"]))
        q = dict(rows[0], expected=98765)
        self.assertEqual(supply(q,q["operands"]),supply(rows[0],q["operands"]))

    def test_non_numeric_wrong_unit_or_inverted_pair(self):
        q = fixture()[0]
        for values in ([True,0],[3,3],[1,2],[3,-1],[4,None]):
            with self.assertRaises(ValueError):
                supply(q,values)
        for value in (None,True,"20"):
            self.assertIsNone(number(output(value)))
        self.assertIsNone(number(output(20,"wrong")))
        self.assertEqual(number(output(20)),20)

    def test_manual_is_model_specific_but_explicit_operands_shared(self):
        rows = []
        for i,y in enumerate((21,20)):
            parent = dict(direct=y,manual=41-y,from_parent_reads=41-y,given=20)
            rows.append(dict(id=str(i),expected=20,parent=parent,base=dict(parent,manual=20)))
        base = compare_rows(rows,"base")
        self.assertEqual(base["follows_parent_subtraction"],2)
        self.assertEqual(base["manual"]["correct"],2)
        self.assertEqual(base["from_parent_reads"],dict(correct=1,gained=["0"],lost=["1"]))


if __name__=="__main__":
    unittest.main()
