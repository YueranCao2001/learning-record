"""Tiny correctness paths for the post-verdict diagnostic."""
import unittest
from pathlib import Path
from unittest.mock import patch

import trace_triad_v23 as t


def case(key, pattern):
    def answer(bit):
        return {"formatted":{"status":"correct" if bit=="1" else "wrong_numeric"}}
    return dict(case_id=key, outputs={a:answer(b) for a,b in zip(t.ARMS, pattern, strict=True)})


class TestPath(unittest.TestCase):
    def test_canceling_changes(self):
        z = t.trace([case("a","1000"), case("b","0111"), case("c","1101")])
        self.assertEqual(z["paths"], {"1000":["a"],"0111":["b"],"1101":["c"]})
        self.assertEqual(z["correct"], dict(base=2,parent=2,cross=1,triad=2))
        self.assertEqual(z["same_cross_triad"],2)

    def test_invalid_path(self):
        row = case("a","1110")
        with self.assertRaises(ValueError):
            t.trace([row,row])
        del row["outputs"]["parent"]
        with self.assertRaises(ValueError):
            t.trace([row])

    def test_drop_whole_scene(self):
        rows = [dict(case(str((flag,i,role)), "1110" if i==3 else "1111"), scene=i,
                     value_labels=flag, task="difference", role=role, tick_step=10 if i<=8 else 20)
                for i in range(1,17) for role in t.GAPS for flag in t.VIEWS]
        out = t.detail(rows,{2,3})
        for view in t.VIEWS.values():
            part = out[view]
            self.assertEqual(part["cells"]["unchanged_rank"]["correct"]["triad"],42)
            self.assertEqual(part["leave_one_scene_out_delta_vs_base"]["3"],0)
            self.assertEqual(part["leave_one_scene_out_delta_vs_base"]["2"],-3)
        with self.assertRaises(ValueError):
            t.detail(rows[:-1],{2,3})

    def test_closed_before_trace(self):
        with patch.object(t,"sha",return_value="changed"), patch.object(t,"panel") as build:
            with self.assertRaisesRegex(ValueError,"verdict"):
                t.run(Path("never"), False)
            build.assert_not_called()


if __name__=="__main__":
    unittest.main()
