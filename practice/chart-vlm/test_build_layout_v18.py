"""Synthetic controls for rigid translation and moving-prompt selection."""
import unittest
from pathlib import Path

from build_layout_v18 import SHIFTS, dataset, design, translated


class LayoutTests(unittest.TestCase):
    def test_exact_translation_on_both_axes(self):
        from PIL import Image

        bg = (249,251,255)
        original = Image.new("RGB",(32,24),bg)
        marks = {(0,0):(255,0,0),(9,7):(0,255,0),(23,15):(0,0,255)}
        for p,color in marks.items():
            original.putpixel(p,color)
        before = original.tobytes()
        self.assertEqual(SHIFTS,{"right":(8,0),"down":(0,8)})
        for name,(x,y) in SHIFTS.items():
            expected = Image.new("RGB",original.size,bg)
            for (i,j),color in marks.items():
                expected.putpixel((i+x,j+y),color)
            actual = translated(original,name,bg)
            self.assertEqual(actual.size,original.size)
            self.assertEqual(actual.tobytes(),expected.tobytes())
            self.assertEqual(original.tobytes(),before)

    def test_clipping_one_changed_channel(self):
        from PIL import Image

        for name,pos in (("right",(24,1)),("down",(1,16))):
            original = Image.new("RGB",(32,24),"white")
            original.putpixel((4,4),(0,0,0))
            original.putpixel(pos,(255,254,255))
            with self.assertRaisesRegex(ValueError,"clip"):
                translated(original,name,"white")

    def test_metadata_and_selection(self):
        probe = []
        for scene in range(1,17):
            for d in (0,1,5):
                for role in ("diff","high","low"):
                    key = f"point-v18-probe-{scene:02d}-{d}-{role}"
                    probe.append(dict(scene=scene,offset=d,case_id=key,role=role,
                                      moving="high" if scene%2 else "low",
                                      task="difference" if role=="diff" else "read",
                                      question=f"ask {role}",expected=30+d,value_labels=False,
                                      image_path="images/"+key+".png",image_sha256="source"))
        derived = design(probe)
        self.assertEqual(len(derived),96)
        self.assertEqual(len({r["image_path"] for r in derived}),96)
        for q in (r for r in probe if r["role"]==r["moving"]):
            group = [r for r in derived if r["source_id"]==q["case_id"]]
            self.assertEqual({r["layout"] for r in group},{"right","down"})
            for row in group:
                self.assertNotIn("image_sha256",row)
                self.assertEqual({k for k in q if q[k]!=row.get(k)},{"case_id","image_path","image_sha256"})
        with self.assertRaisesRegex(ValueError,"grid"):
            design(probe[:-1])
        with self.assertRaisesRegex(ValueError,"grid"):
            design(probe+[probe[-1]])

    def test_replay_is_read_only(self):
        with self.assertRaisesRegex(ValueError,"choose render or replay"):
            dataset(Path(),replay=True,render=True)


if __name__=="__main__":
    unittest.main()
