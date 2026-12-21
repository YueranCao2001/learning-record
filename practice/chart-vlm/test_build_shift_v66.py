"""Replay archived v66 training questions with the standard library. No holdout is opened."""
import builtins
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import build_shift_v66 as b


class ShiftTraining(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = b.DAY/"shift-v66"
        cls.audit = b.load(cls.root/"data/audit.json")
        cls.rows = b.build(cls.root)
        cls.blocked = {tuple(map(int,s.split(","))) for s in cls.audit["excluded_pairs"]}

    def test_archive_is_exact_without_renderer_or_model(self):
        original = builtins.__import__
        def pure(name,*args,**kwargs):
            if name.split(".")[0] in {"PIL","torch","transformers"}:
                raise AssertionError("offline replay imported "+name)
            return original(name,*args,**kwargs)
        with patch("builtins.__import__",side_effect=pure),patch.object(b,"inventory") as old:
            self.assertEqual(b.build(self.root),self.rows)
            old.assert_not_called()
        self.assertEqual(b.lines(self.rows),(self.root/"data/manifest.jsonl").read_bytes())
        self.assertEqual(self.audit["manifest"],b.sha(self.root/"data/manifest.jsonl"))

    def test_no_old_pair_or_cross_scene_reuse(self):
        self.assertEqual(len(self.blocked),827)
        self.assertEqual(b.validate_projection(self.blocked),self.blocked)
        pairs = [tuple(q["operands"]) for q in self.rows[2::3]]
        seen = set()
        for offset in range(0,len(self.rows),9):
            visible = b.cooccurrences(self.rows[offset:offset+9])
            self.assertEqual(len(visible),17)
            self.assertFalse(visible & seen)
            seen.update(visible)
        self.assertEqual(len(seen),544)
        self.assertEqual(Counter(Counter(pairs).values()),{2:32,1:32})
        self.assertFalse(set(pairs) & self.blocked)
        self.assertEqual(len(seen & self.blocked),self.audit["incidental_overlap"])
        with self.assertRaisesRegex(ValueError,"target or series reuse"):
            b.validate(self.rows,self.blocked | {pairs[0]})

    def test_prompt_order_and_matching_reads(self):
        self.assertEqual(len(self.rows),288)
        self.assertTrue(all(q["split"]=="train" and not any(ch.isdigit() for ch in q["question"])
                            for q in self.rows))
        for i in range(0,288,3):
            high,low,diff = self.rows[i:i+3]
            self.assertEqual([q["role"] for q in (high,low,diff)],["high","low","diff"])
            self.assertEqual(diff["task"],"difference")
            self.assertEqual(diff["scene"],1+i//9)
            self.assertEqual(diff["view"],("coarse","dense","shift")[i//3%3])
            self.assertEqual(diff["operands"],[high["expected"],low["expected"]])
            self.assertEqual(diff["expected"],high["expected"]-low["expected"])
            for j,q in enumerate((high,low)):
                k = diff["indices"][j]
                self.assertEqual(q["task"],"read")
                self.assertEqual(q["point"],k)
                self.assertEqual(q["expected"],diff["values"][k])
                self.assertEqual(q["read_label"],diff["operand_labels"][j])
                self.assertEqual(q["read_label"],diff["labels"][k])
                self.assertEqual(q["image_sha256"],diff["image_sha256"])
                self.assertIn(q["read_label"],q["question"])
                self.assertIn(q["read_label"],diff["question"])

    def test_unchanged_geometry_and_equal_translation(self):
        for i in range(0,288,9):
            a,b0,c = self.rows[i+2:i+9:3]
            self.assertEqual((a["intervals"],b0["intervals"],c["intervals"]),(16,32,32))
            self.assertEqual(a["tick_step"],2*b0["tick_step"])
            self.assertEqual(c["tick_step"],b0["tick_step"])
            for key in ("scene","labels","title","unit","color","question","indices","chart_type",
                        "top_tick","expected","value_labels"):
                self.assertEqual(a[key],b0[key])
                self.assertEqual(a[key],c[key])
            self.assertEqual(a["values"],b0["values"])
            high,low = c["indices"]
            delta = [n-o for o,n in zip(a["values"],c["values"],strict=True)]
            self.assertEqual(delta[high],delta[low])
            self.assertNotEqual(delta[low],0)
            self.assertEqual(delta.count(0),3)
            self.assertEqual(len({q["image_sha256"] for q in (a,b0,c)}),3)
            self.assertEqual([b.ordinate(a,v) for v in a["values"]],[b.ordinate(b0,v) for v in b0["values"]])

    def test_all_pixel_positions_have_unique_integer_inverses(self):
        count = 0
        for row in self.rows[::3]:
            top = row["top_tick"]
            domain = (240,313) if top==320 else (480,620)
            origins = Counter(b.ordinate(row,n) for n in range(top+1))
            for v in row["values"]:
                self.assertTrue(domain[0]<=v<=domain[1])
                self.assertEqual(origins[b.ordinate(row,v)],1)
                count += 1
            ticks = [b.ordinate(row,v) for v in range(0,top+1,row["tick_step"])]
            self.assertEqual({a-c for a,c in zip(ticks,ticks[1:])},{28 if row["view"]=="coarse" else 14})
        self.assertEqual(count,480)

    def test_interleaved_types_and_gap_diversity(self):
        dense = self.rows[5::9]
        self.assertEqual([(q["chart_type"],q["tick_step"]) for q in dense],
                         [("bar",10),("bar",20),("line",10),("line",20)]*8)
        for block in range(0,32,8):
            marked = [q for q in dense[block:block+8] if q["value_labels"]]
            self.assertEqual(len(marked),2)
            self.assertEqual({q["chart_type"] for q in marked},{"bar","line"})
            self.assertEqual({q["tick_step"] for q in marked},{10,20})
        counts = Counter(q["expected"] for q in dense)
        self.assertTrue(all(q["tick_step"]<=q["expected"]<=2*q["tick_step"] for q in dense))
        self.assertEqual(len(counts),27)
        self.assertLessEqual(max(counts.values()),2)
        self.assertNotIn(4,counts)

    def test_evidence_mutation_rejected(self):
        bad = dict(self.audit,excluded_pairs=self.audit["excluded_pairs"][:-1])
        with patch.object(b,"load",return_value=bad),self.assertRaisesRegex(ValueError,"projection"):
            b.build(self.root)
        swapped = [self.rows[1],self.rows[0],*self.rows[2:]]
        raw = Path.read_bytes
        def reordered(path):
            return b.lines(swapped) if path==self.root/"data/manifest.jsonl" else raw(path)
        with patch.object(Path,"read_bytes",reordered),self.assertRaisesRegex(ValueError,"replay mismatch"):
            b.build(self.root)
        duplicate = [dict(r,image_sha256="0"*64) for r in self.rows]
        with patch.object(b,"read",return_value=duplicate),self.assertRaisesRegex(ValueError,"image drift"):
            b.build(self.root)
        with self.assertRaisesRegex(ValueError,"empty data directory"):
            b.build(self.root,font=Path("unused"))

    def test_no_legal_pair_is_a_hard_failure(self):
        pool = b.domain(10)
        with self.assertRaisesRegex(ValueError,"insufficient unseen"):
            b.design({(h,l) for h in pool for l in pool if h>l})


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--images":
        rows = b.build(Path(sys.argv[2]),images=True)
        print("Verified pixels:",len(rows)//3,"charts,",len(rows)//3*5,"points")
    else:
        unittest.main()

