"""Trace verification does not require a GPU or a local model."""
import unittest

from build_adjacent_v41 import y_at
from pixels_adjacent_v41 import verify


def inputs():
    rows, trace = [], []
    for s in range(24):
        for variant, delta in (("anchor",0), ("high",1), ("low",-1)):
            values = [25+max(delta,0),24+min(delta,0),12,35,48]
            common = dict(scene=s, variant=variant, image_id=f"{s}-{variant}")
            rows.extend([dict(common,values=values,tick_step=10)]*3)
            ys = [y_at(k,10) for k in values]
            if delta == 0:
                anchor = ys
            trace.append(dict(common, tensor_sha256=f"{len(trace):064x}",grid=[1,30,48],centers=ys,
                              delta_rows=[a-b for a,b in zip(anchor,ys)],changed_patch_rows=abs(delta)))
    return rows, trace


class TraceTests(unittest.TestCase):
    def test_complete(self):
        self.assertEqual(verify(*inputs())["interventions"], 48)

    def test_collapsed_input(self):
        rows, trace = inputs()
        trace[0]["tensor_sha256"] = trace[1]["tensor_sha256"]
        with self.assertRaisesRegex(ValueError, "identical processor"):
            verify(rows,trace)

    def test_false_change(self):
        rows, trace = inputs()
        trace[1]["changed_patch_rows"] = 0
        with self.assertRaisesRegex(ValueError, "no measurable"):
            verify(rows,trace)

    def test_wrong_raster(self):
        rows, trace = inputs()
        trace[2]["centers"][0] += 1
        with self.assertRaisesRegex(ValueError, "coordinates"):
            verify(rows,trace)


if __name__ == "__main__":
    unittest.main()
