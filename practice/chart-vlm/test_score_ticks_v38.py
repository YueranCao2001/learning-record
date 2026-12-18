"""Tests with synthetic answers, never model calls or a real holdout."""
import unittest

from score_ticks_v38 import MODELS, primary, parts, triads, summarize


def row(scene, position, expected, repeat, ticks):
    def response(value):
        return {"formatted":{"status":"correct" if value==expected else "wrong_numeric",
                             "observed":value,"unit_correct":True}}
    return dict(scene=scene,position=position,expected=expected,outputs=dict(
        zip(MODELS,map(response,[expected,repeat,ticks]),strict=True)))


def fixture(gains, lose_tick=False):
    rows=[]
    for i in range(1,17):
        rows.append(row(i,"tick",80,80,79 if lose_tick and i==3 else 80))
        rows.append(row(i,"inside",53,55,53 if i<=gains else 55))
        rows.append(row(i,"mixed",27,25,25))
    return rows


class StudyTests(unittest.TestCase):
    def test_delete_one(self):
        check=primary(fixture(1))
        self.assertFalse(check["passes_diagnostic"])
        self.assertEqual(check["strata"]["inside"]["paired"]["leave_one_out"]["1"],0)
        self.assertTrue(primary(fixture(2))["passes_diagnostic"])

    def test_tick_protection(self):
        check=primary(fixture(16,True))
        self.assertTrue(check["stable_inside"])
        self.assertFalse(check["passes_diagnostic"])
        self.assertEqual(check["strata"]["tick"]["paired"]["lost"],[3])

    def test_missing_scene(self):
        with self.assertRaisesRegex(ValueError,"missing scene"):
            primary(fixture(2)[1:])

    def test_numeric_denominator(self):
        samples=[row(1,"inside",53,54,None),row(2,"inside",53,55,56)]
        summary=summarize(samples,"ticks")
        self.assertEqual((summary["correct"],summary["numeric"],summary["mae"]),(0,1,3))

    def test_triad(self):
        rows=fixture(3)
        for i,q in enumerate(rows):
            q["role"]=("high","low","diff")[i%3]
        result=triads(rows)
        self.assertEqual(len(result["ticks"]["both"]),3)
        self.assertEqual(result["ticks"]["all_three"],[])
        self.assertEqual(len(result["repeat"]["consistent"]),16)

    def test_offset_limits(self):
        samples=[]
        for i in range(16):
            for role,expected,output in [("high",53,55),("lower",40,40),("offset",13,20)]:
                samples.append(dict(row(i,"inside",expected,expected,output),
                                    case_id=str(i) if role=="high" else str(i)+role,
                                    reference=str(i),role=role,tick_step=20,image_sha256=str(i)))
        result=parts(samples,False)
        self.assertEqual(result["metrics"]["ticks"]["valid_parts"],0)
        self.assertEqual(result["metrics"]["repeat"]["both"],16)
        samples[1]["image_sha256"]="drift"
        with self.assertRaisesRegex(ValueError,"ambiguous pair"):
            parts(samples,False)


if __name__=="__main__":
    unittest.main()
