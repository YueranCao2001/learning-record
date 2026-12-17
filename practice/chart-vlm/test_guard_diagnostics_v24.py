"""Do not conflate changes in training answers with recovery of old errors."""
import unittest
from audit_residual_v25 import focus
from retention_guard_v24 import counts


def example(i,a,b,c):
    def output(flag):
        return {"formatted":{"status":"correct" if flag else "wrong_numeric","observed":1 if flag else 5}}
    return dict(case_id=str(i),value_labels=True,task="difference",operands=[5,4],expected=1,
                outputs=dict(base=output(a),plain=output(b),guard=output(c),residual=output(c)))


class Diagnostics(unittest.TestCase):
    def test_same_total_different_retention(self):
        d = counts([example(1,1,0,1),example(2,0,1,0)])
        self.assertEqual(d["correct"],dict(base=1,plain=1,guard=1))
        self.assertEqual(d["changes"]["plain_to_guard"]["gained_ids"],["1"])
        self.assertEqual(d["changes"]["plain_to_guard"]["lost_ids"],["2"])

    def test_no_duplicate(self):
        q = example(1,1,1,1)
        with self.assertRaises(ValueError):
            counts([q,q])

    def test_old_losses(self):
        rows = [example(i,1,0,i<2) for i in range(6)]
        ids = [str(i) for i in range(5)]
        self.assertEqual(sum(q["correct"] for q in focus(rows,ids)),2)
        with self.assertRaises(ValueError):
            focus(rows,ids[:-1])
        rows[0]["value_labels"] = False
        with self.assertRaises(ValueError):
            focus(rows,ids)


if __name__=="__main__":
    unittest.main()
