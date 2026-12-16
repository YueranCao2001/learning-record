"""Known marker, bar, and corruption fixtures for the v18 pixel gate."""
import json
from pathlib import Path
import unittest
from unittest.mock import patch

from pixel_point_v18 import check_pair, verify_pixels


def sample(kind="bar", moving="high", offset=1, start=92):
    from PIL import Image, ImageDraw

    rows, images = [], {}
    color = "#184F79"
    for k in (0,offset):
        h = start+(k if moving == "high" else 0)
        l = start-15-(k if moving == "low" else 0)
        values = [135,h,27,104,l]
        row = dict(task="difference",scene=1,offset=k,moving=moving,chart_type=kind,indices=[1,4],
                   color=color,question="test",values=values,expected=h-l,gap=h-l,operands=[h,l],
                   value_labels=False,tick_step=20,top_tick=160,image_path=str(k))
        rows.append(row)
        image = Image.new("RGB",(752,480),"white")
        draw = ImageDraw.Draw(image)
        points = [(x,392-round(v*1.7)) for x,v in zip((157,278,400,522,643),values)]
        if kind == "line":
            draw.line(points,fill=color,width=5)
        for x,y in points:
            if kind == "line":
                draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline="white")
            else:
                draw.rectangle((x-32,y,x+32,391),fill=color)
        images[Path(str(k))] = image
    return rows, images


class PixelTest(unittest.TestCase):
    def test_displacements(self):
        moves = {1:set(),5:set()}
        for kind in ("bar","line"):
            for moving in ("high","low"):
                for offset in moves:
                    for start in range(90,95):
                        rows, images = sample(kind,moving,offset,start)
                        with patch("PIL.Image.open",side_effect=images.__getitem__):
                            before, after = check_pair(Path(),*rows)
                        moves[offset].add((after-before)*(1 if moving=="low" else -1))
        self.assertEqual(moves,{1:{1,2},5:{8,9}})

    def test_changed_title(self):
        rows, images = sample("line","low",5)
        images[Path("5")].putpixel((307,50),(10,10,10))
        with patch("PIL.Image.open",side_effect=images.__getitem__), self.assertRaisesRegex(ValueError,"outside"):
            check_pair(Path(),*rows)

    def test_no_shift_and_altered_stationary_bar(self):
        for move in (False,True):
            rows, images = sample()
            if move:
                images[Path("1")].putpixel((400,364),(1,2,3))
            else:
                images[Path("1")] = images[Path("0")].copy()
            with patch("PIL.Image.open",side_effect=images.__getitem__), self.assertRaisesRegex(ValueError,"ink"):
                check_pair(Path(),*rows)

    def test_grid_and_counts(self):
        arms = {k:[dict(task="read")] for k in ("difference","probe")}
        for split,n,offsets in (("difference",24,(0,1)),("probe",16,(0,1,5))):
            arms[split].extend(dict(task="difference",scene=i,offset=k) for i in range(1,n+1) for k in offsets)
        with patch("pixel_point_v18.check_pair",side_effect=lambda f,a,b:(100,100+2 if b["offset"]==1 else 109)):
            out = verify_pixels(Path(),arms)
            self.assertEqual(out,json.loads(json.dumps(out)))
            self.assertEqual(out["difference"]["movement_px"],{"1":{"2":24}})
            self.assertEqual(out["probe"]["movement_px"],{"1":{"2":16},"5":{"9":16}})
            arms["probe"].append(arms["probe"][-1])
            with self.assertRaisesRegex(ValueError,"scene grid"):
                verify_pixels(Path(),arms)


if __name__=="__main__":
    unittest.main()
