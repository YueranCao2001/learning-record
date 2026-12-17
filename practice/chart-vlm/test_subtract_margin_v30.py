import unittest

from subtract_margin_v30 import ARMS, pair, summarize


def question(role,gold,value,valid=True):
    result = dict(status="correct" if valid and value==gold else "wrong_numeric",
                  observed=value,unit_correct=valid)
    return dict(case_id=role,task="difference" if len(role)==2 else "read",
                role=role,image_sha256="same",unit="kg",scene=2,value_labels=False,
                expected=gold,outputs={arm:dict(formatted=result) for arm in ARMS})


class SubtractionTest(unittest.TestCase):
    def setUp(self):
        self.row = dict(question("hl",8,7),read_ids=["h","l"],operands=[18,10],
                        both_reads={m:False for m in ARMS})
        self.records = {"h":question("h",18,20),"l":question("l",10,12)}

    def test_equal_errors_cancel(self):
        row = pair(self.row,self.records)
        out = summarize([row],"margin")
        self.assertEqual((out["gained"],out["both_reads"],out["cancellation"]),(1,0,1))

    def test_no_absolute_value_or_unit_repair(self):
        self.records["h"] = question("h",18,4)
        row = pair(self.row,self.records)
        self.assertEqual(row["models"]["margin"]["delta"],-8)
        self.assertFalse(row["models"]["margin"]["computed_ok"])
        self.records["h"] = question("h",18,20,False)
        self.assertIsNone(pair(self.row,self.records)["models"]["margin"]["delta"])

    def test_reject_wrong_pair(self):
        self.records["h"]["value_labels"] = True
        with self.assertRaisesRegex(ValueError,"mixed views"):
            pair(self.row,self.records)
        self.records["h"]["value_labels"] = False
        self.row["read_ids"].reverse()
        with self.assertRaisesRegex(ValueError,"wrong order"):
            pair(self.row,self.records)


if __name__=="__main__":
    unittest.main()
