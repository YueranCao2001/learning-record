"""Check that matched training differs only in the duplicate view."""
from copy import deepcopy
from unittest import TestCase,main

from train_axis_v26 import ARMS, compare


def fixtures():
    arms = {name:[] for name in ARMS}
    for i in range(48):
        for j in (1,2):
            row = dict(case_id=f"{i}-{j}",scene=i+1,copy=j,question="read",
                       expected=4,values=[1,3,4,7,9],point=2,read_label="third",
                       unit="kg",tick_step=10,value_labels=False,chart_type="line",
                       color="blue",source_group="source",split="train",task="read",bins=8,
                       image_sha256=str(i))
            arms["repeat"].append(row)
            arms["axis"].append(dict(row) if j==1 else dict(row,bins=10,image_sha256=str(i+48)))
    records = {k:dict(step_logs=[dict(step=n,case_id=x["case_id"],supervised_tokens=17)
                                 for n,x in enumerate(items,1)]) for k,items in arms.items()}
    return records,arms


class Training(TestCase):
    def test_matched(self):
        compare(*fixtures())

    def test_sham_intervention(self):
        rec,arms = fixtures()
        arms["axis"] = deepcopy(arms["repeat"])
        with self.assertRaises(ValueError):
            compare(rec,arms)

    def test_changed_tasks(self):
        for key,val in [("image_sha256","48"),("expected",5),("question","new"),("point",1),
                        ("split","holdout"),("bins",10),("value_labels",True)]:
            rec,arms = fixtures()
            arms["axis"][0][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(rec,arms)

    def test_changed_order_or_budget(self):
        for key,val in [("case_id","x"),("step",2),("supervised_tokens",16)]:
            rec,arms = fixtures()
            rec["repeat"]["step_logs"][0][key] = val
            with self.subTest(key=key), self.assertRaises(ValueError):
                compare(rec,arms)


if __name__=="__main__":
    main()
