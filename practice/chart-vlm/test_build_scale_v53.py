"""Check the training fixtures, pixel positions and diagnostic isolation."""
from collections import Counter
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import build_scale_v53 as b
import text_scale_v53 as text


class Scales(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.blocked,cls.prior,_,cls.names,_=b.inventory()
        cls.rows,cls.probes=b.design(cls.blocked,cls.prior,cls.names)

    def test_two_views(self):
        self.assertEqual(len(self.rows),192)
        self.assertEqual(len({q["image_path"] for q in self.rows}),64)
        for offset in range(0,192,6):
            coarse,dense=self.rows[offset:offset+3],self.rows[offset+3:offset+6]
            self.assertEqual([q["role"] for q in dense],["high","low","diff"])
            for a,d in zip(coarse,dense,strict=True):
                self.assertEqual((a["view"],d["view"]),("coarse","dense"))
                self.assertEqual(a["tick_step"],2*d["tick_step"])
                for k in ("scene","labels","title","chart_type","color","unit","values","question",
                          "task","expected","top_tick","indices"):
                    self.assertEqual(a[k],d[k])
                self.assertNotEqual(a["image_path"],d["image_path"])
                self.assertFalse(a["value_labels"] or d["value_labels"])
                self.assertEqual(a["split"],"train")
                self.assertEqual(d["split"],"train")
        self.assertEqual(Counter((q["chart_type"],q["tick_step"]) for q in self.rows[5::6]),
                         {(kind,step):8 for kind in ("bar","line") for step in (10,20)})

    def test_identifiable_values(self):
        counts=Counter()
        for q in self.rows[5::6]:
            origins=Counter(b.ordinate(q,n) for n in range(1,q["top_tick"]))
            for value in q["values"]:
                self.assertEqual(origins[b.ordinate(q,value)],1)
                self.assertTrue(161<=value<=230 or 320<=value<=454)
            counts.update(b.location(v,q["tick_step"]) for v in q["operands"])
        self.assertEqual(counts,{"tick":24,"half":24,"other":16})

    def test_isolation(self):
        old={tuple(sorted(v)) for v in self.prior}
        targets={tuple(q["operands"]) for q in self.probes}
        self.assertEqual(len(targets),32)
        self.assertEqual(len(b.cooccurrences(self.rows)),320)
        self.assertFalse(targets & self.blocked)
        self.assertFalse({tuple(sorted(q["values"])) for q in self.rows}&old)
        self.assertFalse({label for q in self.rows for label in q["labels"]}&self.names)
        with self.assertRaisesRegex(ValueError,"insufficient unseen pairs"):
            b.design({(h,l) for h in b.domain(10) for l in b.domain(10)},self.prior,self.names)

    def test_questions(self):
        for i,probe in enumerate(self.probes):
            for view in range(2):
                idx=6*i+3*view
                h,l,d=self.rows[idx:idx+3]
                self.assertEqual([h["expected"],l["expected"]],d["operands"])
                self.assertEqual([h["read_label"],l["read_label"]],d["operand_labels"])
                self.assertEqual(d["expected"],h["expected"]-l["expected"])
                for f in ("operands","operand_labels","expected","scene","unit"):
                    self.assertEqual(d[f],probe[f])
                for q in (h,l,d):
                    self.assertNotRegex(q["question"],r"\d")
                for q in (h,l):
                    self.assertIn(q["read_label"],q["question"])
                    self.assertIn(q["read_label"],d["question"])
                    self.assertEqual(q["values"][q["point"]],q["expected"])
                    self.assertEqual(q["labels"][q["point"]],q["read_label"])
                    self.assertIn(f'{q["read_label"]}有{q["expected"]}{q["unit"]}',probe["question"])

    def test_text_mode(self):
        self.assertEqual(len(self.probes),32)
        for q in self.probes:
            self.assertNotIn("image_path",q)
            self.assertEqual(q["split"],"diagnostic")
            msg=text.messages(q["question"],"fixture")
            self.assertEqual([m["role"] for m in msg],["system","user"])
            self.assertEqual([c["type"] for m in msg for c in m["content"]],["text","text"])
            self.assertEqual(msg[1]["content"][0]["text"],q["question"])

    def test_reject_image_and_reorder(self):
        rec=dict(manifest_sha256="x",cases=1,runner_sha256="x",modality="text_only",
                 baseline_sha256=text.BASELINE,generation=dict(do_sample=False,max_new_tokens=64))
        first=self.probes[:1]
        for identifier,grid in ((first[0]["case_id"],[1,32,48]),("unrelated",[])):
            raw=[dict(case_id=identifier,image_grid_thw=grid)]
            with patch.object(text,"sha",return_value="x"),patch.object(text,"load",return_value=rec), \
                 patch.object(text,"read",return_value=raw),self.assertRaisesRegex(ValueError,"mismatched answer"):
                text.results(Path("."),Path("text.jsonl"),first)


def check_pixels(root):
    from PIL import Image, ImageColor, ImageChops
    data=b.build(root,images=True)
    counts=Counter()
    for a,d in zip(data[::6],data[3::6],strict=True):
        with Image.open(root/"data"/a["image_path"]) as coarse, Image.open(root/"data"/d["image_path"]) as dense:
            ink=ImageColor.getrgb(a["color"])
            masks=[]
            for q,image in ((a,coarse),(d,dense)):
                b.check(image.mode=="RGB" and image.size==b.SIZE,"invalid canvas")
                for x,value in zip(b.XS,q["values"],strict=True):
                    y=b.ordinate(q,value)
                    col=[image.getpixel((x,i)) for i in range(image.height)]
                    if q["chart_type"]=="bar":
                        b.check([i for i,p in enumerate(col) if p==ink]==list(range(y,b.PLOT[3])),"bar height")
                    else:
                        background=ImageColor.getrgb("#F9FBFF")
                        centers=[j for j in range(7,image.height-7) if col[j-7]==col[j+7]==background
                                 and col[j-6:j+7]==[ink]*13]
                        b.check(centers==[y],"line marker position")
                    counts[q["view"],q["chart_type"]]+=1
                masks.append(ImageChops.difference(image,Image.new("RGB",image.size,ink)).convert("L")
                             .point(lambda value: int(value==0)*255))
            b.check(ImageChops.difference(*masks).getbbox() is None,"different feature pixels")
            b.check(ImageChops.difference(coarse,dense).getbbox() is not None,"unchanged grid")
    b.check(sum(counts.values())==320,"incomplete pixel audit")
    return counts


if __name__=="__main__":
    if len(sys.argv)==3 and sys.argv[1]=="--images":
        print(check_pixels(Path(sys.argv[2])))
    else:
        unittest.main()
