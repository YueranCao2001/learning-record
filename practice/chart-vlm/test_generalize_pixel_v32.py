"""Scope diagnostics use synthetic inputs here; no second try on any v31 question."""
from importlib.util import find_spec
from io import BytesIO
import unittest
from unittest.mock import patch

import generalize_pixel_v32 as scope


class ScopeTests(unittest.TestCase):
    def test_frozen_reader_and_archived_model(self):
        originals,labels,outputs,report = scope.sources()
        self.assertEqual((len(originals),len(labels)),(48,48))
        for group,view in ((originals,"axis"),(labels,"labels")):
            hits = sum(outputs[r["case_id"]]["formatted"]["status"]=="correct" for r in group)
            self.assertEqual(hits,report["groups"][view]["all"]["models"]["margin"]["direct_correct"])

    def test_target_versus_context_ambiguity(self):
        def classify(limit,indices):
            values = [1,5,10,15,20]
            dots = [[0,scope.y_at(v,limit)] for v in values]
            return scope.ambiguity(dict(values=values,top_tick=limit,indices=indices),dots)
        self.assertEqual(classify(170,[0,1]),"none")
        self.assertEqual(classify(340,[0,1]),"none")
        # At 0.8 px/unit, 2 and 3 both project onto the second pixel.
        values = [2,5,10,15,20]
        dots = [[0,scope.y_at(v,340)] for v in values]
        row = dict(values=values,top_tick=340,indices=[0,1])
        self.assertEqual(scope.ambiguity(row,dots),"target")
        self.assertEqual(scope.ambiguity(dict(row,indices=[3,4]),dots),"distractors_only")

    def test_no_retry(self):
        reply = {"status":"decline","reason":"unsupported"}
        with patch.object(scope,"recognize",return_value=reply) as reader:
            self.assertEqual(scope.observe(b"source","question","font"),"unsupported")
            reader.assert_called_once_with(b"source","question","font")

    def test_rejection_and_denominator(self):
        hit = {"values":[15,5,8,9,12],"indices":[0,1],"answer":10,"unit":"个"}
        flags = dict(raw=False,formatted=True)
        entry = dict(geometry=1,original=hit,labeled="decline",corner="decline",unit="个",expected=10,
                     margin=flags,margin_labels=flags,ambiguity="none")
        stats = scope.summarize([entry,dict(entry,original="ambiguous",ambiguity="target")])
        self.assertEqual(stats["n"],2)
        self.assertEqual(stats["pixel"]["original"]["accepted"],1)
        self.assertEqual(stats["pixel"]["corner"]["correct"],0)
        self.assertEqual(stats["original_accepted_then_corner_declined"],1)
        self.assertEqual(stats["margin_direct"],{"raw":0,"formatted":2})
        self.assertFalse(scope.correct(dict(hit,unit="份"),entry))
        with self.assertRaises(ValueError):
            scope.correct(dict(hit,answer=11),entry)

    @unittest.skipUnless(find_spec("PIL"),"requires Pillow")
    def test_single_corner_channel(self):
        from PIL import Image, ImageChops
        image = Image.new("RGB",(752,480),(249,251,255))
        stream = BytesIO()
        image.save(stream,format="PNG")
        with Image.open(BytesIO(scope.corner(stream.getvalue()))) as changed:
            self.assertEqual(changed.getpixel((0,0)),(248,251,255))
            self.assertEqual(ImageChops.difference(image,changed).getbbox(),(0,0,1,1))


if __name__=="__main__":
    unittest.main()
