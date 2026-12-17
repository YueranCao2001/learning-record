from copy import deepcopy
import unittest
import prefix_triad_v23 as p


def data():
    task = dict(case_id="example", expected=12, observed=dict(base=12,triad=3),lost=True)
    def digit(n):
        return dict(top=n,maximum=7,digits=[7 if d==n else 0 for d in range(10)])
    outputs = dict(base=dict(fenced=digit(1),plain=digit(2)),triad=dict(fenced=digit(1),plain=digit(3)))
    return dict(tasks=[task], records={"example":outputs}, digit_ids=list(range(10)))


class Prefix(unittest.TestCase):
    def test_first_digit_only(self):
        x = data()
        first = p.summarize(x,x["tasks"])["lost"]
        self.assertEqual(first["first_digit"],{arm:dict(plain=0,fenced=1) for arm in p.NATIVE})
        self.assertEqual(first["native_mismatch"],dict(base=[],triad=[]))

    def test_non_digit_is_miss_and_native_drift(self):
        x = data()
        x["records"]["example"]["base"]["fenced"]["top"] = 12
        first = p.summarize(x,x["tasks"])["all"]
        self.assertEqual(first["first_digit"]["base"]["fenced"],0)
        self.assertEqual(first["native_mismatch"]["base"],["example"])

    def test_invalid_records(self):
        for field,value in (("maximum",6),("digits",[0]*10),("top",2),("maximum",float("inf"))):
            x = data()
            x["records"]["example"]["triad"]["plain"][field] = value
            with self.subTest(field=field,value=value),self.assertRaises(ValueError):
                p.summarize(x,x["tasks"])
        x = data()
        tasks = deepcopy(x["tasks"])
        tasks[0]["expected"] = 13
        with self.assertRaises(ValueError):
            p.summarize(x,tasks)


if __name__=="__main__":
    unittest.main()
