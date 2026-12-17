"""Offline eligibility, prefix boundary and cache metadata checks. No model imports."""
from array import array
from types import SimpleNamespace
import unittest

from profile_teacher_v29 import DIM, DIGITS, PLAIN, PREFIX, query, report, stats, tasks


def fixture():
    detail = [dict(case_id=str(i),unit="个",input_tokens=3,question="请计算 52 减去 15 的结果，单位为个。",
                   expected=37,output=PLAIN+'37,\n  "unit": "个"\n}',
                   arithmetic={"status":"correct" if i==0 else "wrong_numeric"}) for i in range(48)]
    return dict(detail=detail,may_train=True,eligible=["0"])


class FakeProcessor:
    def __init__(self):
        self.seen = []
        self.tokenizer = SimpleNamespace(encode=self.encode)

    def encode(self,s,add_special_tokens):
        return (PREFIX if s.startswith(PLAIN) else [])+[DIGITS[int(c)] for c in s.removeprefix(PLAIN)]

    def apply_chat_template(self,messages,tokenize,add_generation_prompt):
        return "/".join(x["content"][0]["text"] for x in messages)

    def __call__(self,text,return_tensors):
        self.seen.append(text[0])
        values = [8,9,10]+(PREFIX if text[0].endswith(PLAIN) else [])
        class Batch:
            def __init__(self,v):
                self.v = v
            def __getitem__(self,i):
                return array("i",self.v)
            def tolist(self):
                return [self.v]
        return dict(input_ids=Batch(values),attention_mask=Batch([1]*len(values)))


class TeacherTests(unittest.TestCase):
    def test_eligibility(self):
        self.assertEqual(list(tasks(fixture())),["0"])
        for key,value in (("may_train",False),("eligible",["1"]),("eligible",["0","0"])):
            with self.subTest(key=key),self.assertRaises(ValueError):
                tasks(dict(fixture(),**{key:value}))

    def test_changed_arithmetic(self):
        for key,value in (("expected",38),("unit","份"),("question","请计算 52 减去 15 的结果，单位为个。37")):
            sample = fixture()
            sample["detail"][0][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):
                tasks(sample)

    def test_no_digit_reaches_input(self):
        proc = FakeProcessor()
        query(proc,"question","system",3)
        self.assertEqual(proc.seen,["system/question","system/question"+PLAIN])
        with self.assertRaises(ValueError):
            query(proc,"question","system",4)

    def test_metadata(self):
        rows = tasks(fixture())
        vector = array("f",[1]*DIM)
        record = dict(input_tokens=3,position=3+len(PREFIX)-1,input_sha256="0"*64,
                      first_digit=3,top=DIGITS[3],match=True,**stats(vector))
        make = lambda item:report(rows,{},{"0":item},"1"*64)
        self.assertEqual(make(record)["matches"],1)
        self.assertEqual(make(dict(record,top=0,match=False))["mismatches"],["0"])
        for key,value in (("position",3+len(PREFIX)),("match",False),("first_digit",7),("norm",0.)):
            with self.subTest(key=key),self.assertRaises(ValueError):
                make(dict(record,**{key:value}))
        vector[0] = 2
        self.assertNotEqual(stats(vector)["sha256"],record["sha256"])
        vector[1] = float("nan")
        with self.assertRaises(ValueError):
            stats(vector)


if __name__=="__main__":
    unittest.main()
