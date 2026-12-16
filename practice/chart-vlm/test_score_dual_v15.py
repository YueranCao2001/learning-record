"""Synthetic v15 checks for shape, strict answers, joins and distinct paired denominators."""
import json
import unittest

from score_dual_v15 import MODELS, groups, summarize
from score_transfer_v6 import parse


def request_table():
    rows = []
    for scene in range(1, 17):
        series = (scene+1)//2
        high = 80+series
        for swap in (False, True):
            values = [high, high-9, high-10, 33, 25]
            if swap:
                values[1], values[2] = values[2], values[1]
            for i in (1, 2):
                rows.append(dict(case_id=str(len(rows)), task="difference", question="A-"+str(i),
                                 answer_type="integer", expected=high-values[i], unit="kg", values=values,
                                 indices=[0,i], operands=[high,values[i]], scene=scene, series=series,
                                 value_labels=scene%2==0, chart_type="bar" if series%2 else "line",
                                 swapped=swap, image_sha256=str((scene,swap))))
    return rows


def run(**changes):
    cases = {r["case_id"]:r for r in request_table()}
    scores = {}
    for arm in MODELS:
        preds = {}
        for key, r in cases.items():
            value = changes.get(arm, {}).get(int(key), r["expected"])
            text = value if isinstance(value, str) else json.dumps(dict(answer=value, unit="kg"))
            preds[key] = dict(output=text)
        scores[arm] = parse(cases, preds)
    return summarize([dict(r, outputs={a:scores[a][key] for a in MODELS}) for key,r in cases.items()])


class ProbeTest(unittest.TestCase):
    def test_denominators_and_series(self):
        result = run(dual={4:10})["arms"]["dual"]["raw"]
        self.assertEqual([result[k]["n"] for k in ("all","axis","labels","bar","line")], [64,32,32,32,32])
        summary = result["all"]
        self.assertEqual(summary["scenes"]["all_four"], 15)
        self.assertEqual(summary["series"]["passed"], 7)
        self.assertEqual(result["axis"]["series"]["passed"], 8)
        self.assertEqual(result["labels"]["series"]["passed"], 7)
        self.assertEqual(summary["nine"], dict(n=32, correct=31))
        self.assertEqual(summary["ten"], dict(n=32, correct=32))
        for group in ("images", "prompts"):
            self.assertEqual(summary[group], dict(n=32, both=31, same=1, changed=31, invalid=0))

    def test_answer_changes_and_wrong_unit(self):
        # Both questions on the first chart are correct. The two swapped answers stay put.
        result = run(dual={2:9, 3:10, 4:'{"answer":9,"unit":null}'})["arms"]["dual"]["raw"]["all"]
        self.assertEqual(result["images"], dict(n=32, both=30, same=0, changed=32, invalid=0))
        self.assertEqual(result["prompts"], dict(n=32, both=29, same=2, changed=30, invalid=0))
        self.assertEqual([result[k] for k in ("correct", "answer", "unit", "valid")], [61,62,63,64])

    def test_invalid_and_formatted(self):
        result = run(local={0:"bad", 2:"bad", 4:'```json\n{"answer":9,"unit":"kg"}\n```'})["arms"]["local"]
        raw = result["raw"]["all"]
        self.assertEqual(raw["valid"], 61)
        self.assertEqual(raw["prompts"]["same"], 0)
        self.assertEqual(raw["prompts"]["invalid"], 2)
        self.assertEqual(raw["images"]["invalid"], 3)
        self.assertEqual(result["formatted"]["all"]["correct"], 62)

    def test_gains_losses_by_question_image_scene_series(self):
        moves = run(repeat={1:9, 2:9}, dual={9:9})["comparisons"]["repeat_to_dual"]["raw"]["all"]
        for k, gains, losses in (("cases", ["1","2"], ["9"]), ("prompts", ["0","1"], ["9"]),
                                 ("images", ["0","2"], ["8"]), ("scenes", [1], [3]), ("series", [1], [2])):
            self.assertEqual(moves[k]["gained_ids"], gains)
            self.assertEqual(moves[k]["lost_ids"], losses)
            self.assertEqual(moves[k]["gained"], len(gains))
            self.assertEqual(moves[k]["lost"], len(losses))

    def test_broken_pairs_rejected(self):
        for key,value in (("series", 2), ("scene", 2), ("question", "new"), ("value_labels", True),
                          ("swapped", False), ("operands", [81, 72]), ("case_id", "1"),
                          ("image_sha256", "x"), ("expected", 9)):
            rows = request_table()
            rows[2][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                groups(rows)
        rows = request_table()
        rows[2]["values"][-1] += 1
        with self.assertRaisesRegex(ValueError, "low points"):
            groups(rows)
        rows = request_table()
        for r in rows[4:8]:
            r["series"] = 2
        with self.assertRaisesRegex(ValueError, "series"):
            groups(rows)


if __name__ == "__main__":
    unittest.main()
