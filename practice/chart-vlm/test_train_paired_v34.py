"""CPU checks for matching and the auxiliary loss in paired color training."""
import unittest
from train_paired_v34 import active, schedule, scenes, validate


def fixture(index=1):
    rows = []
    for color in ("red","blue"):
        image = f"{index}_{color}"
        for task,role,y in (("difference","diff",11),("read","high",73),("read","low",62)):
            rows.append(dict(scene=index,case_id=image+"_"+role,task=task,role=role,
                             color=color,image_id=image,image_sha256=image,values=[73,62,40,24,96],
                             indices=[0,1],operands=[73,62],expected=y,unit="items",question=role,
                             value_labels=False,chart_type="bar",tick_step=10,top_tick=100))
    return rows


class PairedTrainingTest(unittest.TestCase):
    def setUp(self):
        self.rows = fixture()
        self.plan = dict(steps=6,epochs=3,seed=608,weight=.5)

    def test_scene_once_per_epoch(self):
        rows = self.rows+fixture(3)
        visits = list(schedule(rows,self.plan))
        self.assertEqual(visits,list(schedule(rows,self.plan)))
        for epoch in (1,2,3):
            self.assertCountEqual([s[0]["scene"] for e,s in visits if e==epoch],[1,3])
        with self.assertRaises(ValueError):
            list(schedule(self.rows,self.plan))

    def test_reject_invalid_scene(self):
        for i,patch in [(1,{"expected":67}),(2,{"role":"high"}),(4,{"image_id":"new"}),
                        (3,{"question":"different"}),(3,{"expected":7}),(3,{"color":"red"}),
                        (2,{"value_labels":True}),(3,{"indices":[1,0]}),(0,{"scene":9})]:
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                batch = fixture()
                batch[i].update(patch)
                scenes(batch)

    def test_matched_difference(self):
        group = scenes(self.rows)[0]
        self.assertEqual(active(group,"direct"),active(group,"joint")[:1])
        self.assertEqual([[v["role"] for v in pair] for pair in active(group,"joint")],
                         [["diff"]*2,["high"]*2,["low"]*2])
        with self.assertRaises(ValueError):
            active(group,"parent")

    def test_auxiliary_scope_and_weight(self):
        group = scenes(self.rows)[0]
        ids = [[q["case_id"] for q in pair] for pair in active(group,"joint")]
        row = dict(scene=1,ids=ids,ce=[.1,.2,.4],loss=.4,tokens=[36,38,38],gradient_norm_before_clip=.2)
        validate(row,group,"joint",self.plan)
        plain = dict(row,ce=[.1],loss=.1,ids=ids[:1],tokens=[36])
        validate(plain,group,"direct",self.plan)
        for patch in (dict(loss=.7),dict(ce=[float("nan")]*3),dict(ids=ids[::-1]),dict(tokens=[36,37,38])):
            with self.subTest(patch=patch),self.assertRaises(ValueError):
                validate(dict(row,**patch),group,"joint",self.plan)
        with self.assertRaises(ValueError):
            validate(row,group,"direct",self.plan)
        with self.assertRaises(ValueError):
            validate(plain,group,"joint",self.plan)


if __name__=="__main__":
    unittest.main()
