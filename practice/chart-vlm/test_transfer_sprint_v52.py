"""Offline guard tests. Reuse only historical measurements, never generate a new panel."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

import transfer_sprint_v52 as t


class Guard(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path=t.V51/"transfer/data"/t.MANIFEST
        cls.old=t.read(cls.path)
        cls.rows=t.read(t.DAY/"mix-v52/data/manifest.jsonl")
        cls.plan=t.load(t.P/"mix-plan-v52.json")

    def test_history_hash(self):
        self.assertEqual(len(t.HISTORY_FILES),509)
        self.assertEqual(t.history_lock(),(self.plan["parent"],self.plan["initial"]))

    def test_truncated_registry(self):
        with patch.object(t,"HISTORY_FILES",[]),self.assertRaises(ValueError):
            t.history_lock()

    def test_no_repeated_exposure(self):
        state=t.v51.inventory(t.V51)
        t.add_panel(state,t.V51)
        before=tuple(map(len,state[:4]))
        t.add_training(state,t.DAY/"mix-v52",self.plan)
        self.assertEqual(before,tuple(map(len,state[:4])))
        with self.assertRaises(ValueError):
            t.add_panel(state,t.V51)

    def test_after_veto(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/"mix-v52"
            t.stop_after(root,"transfer")
            (root/"repeat").mkdir(parents=True)
            with self.assertRaises(ValueError):
                t.stop_after(root,"transfer")

    def test_no_development_opening(self):
        with TemporaryDirectory() as folder:
            root=Path(folder)/"mix-v52"
            self.assertEqual(t.prior_veto(root,None),"dev")
            (root/"transfer").mkdir(parents=True)
            with self.assertRaises(ValueError):
                t.prior_veto(root,None)

    def test_wrong_candidate(self):
        with self.assertRaises(ValueError):
            t.authorize(t.load(t.V51/"scores/dev.json"),"mix")

    def test_original_and_extended_grids(self):
        for n in t.INTERVALS:
            left,top,right,bottom=t.plot(n)
            self.assertEqual((left,right,bottom-top),(96,704,n*14))
            self.assertEqual(bottom+38,t.canvas(n)[1])
            self.assertGreaterEqual(top,64)
            for step in (10,20):
                self.assertEqual(t.tick_audit(step,n)["min_spacing"],14)
                self.assertGreater(t.tick_audit(step,n)["clearance"],0)

    def test_outside_registration(self):
        for n in (23,36):
            with self.assertRaises(ValueError):
                t.plot(n)

    def test_unique_points(self):
        for n in (25,26,27,28):
            for step in (10,20):
                ys=[t.y_at(i,n*step,n) for i in range(1,n*step)]
                counts=t.Counter(ys)
                self.assertEqual(t.unique(step,n),{i for i,y in enumerate(ys,1) if counts[y]==1})

    def test_title_and_unit_clearance(self):
        # Historical v51 point values under the proposed header coordinates.
        rows=t.read(self.path)
        groups=t.sources(t.DAY/"mix-v52")
        for r in rows:
            r["source_group"]=r["source_group"].replace("v51","v52")
            if r["task"]=="difference":
                r["operand_labels"]=[groups[r["source_group"]]["labels"][i] for i in r["indices"]]
        for n in (25,26,27,28):
            for q in rows:
                q["top_tick"]=n*q["tick_step"]
            report,_=t.geometry(rows,groups)
            self.assertGreater(min(c["min_text_gap"] for c in report["charts"].values()),0)

    def test_new_category_coverage(self):
        names=[v for name in t.ORDER for g in t.sources(t.DAY/name).values() for v in g["labels"]]
        self.assertEqual(len(set(names)),240)
        self.assertFalse(set(names)&{n for r in self.old for n in r["labels"]})

    def test_untrusted_training_digest(self):
        with self.assertRaises(ValueError):
            t.add_training((set(),set(),set(),set(),{},{}),t.DAY/"mix-v52",dict(self.plan,manifest=""))


if __name__=="__main__":
    main()
