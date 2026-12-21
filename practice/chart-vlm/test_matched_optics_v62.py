"""Only same-panel diagnostics after the original stopping decision."""
from copy import deepcopy
from unittest import TestCase, main
from unittest.mock import patch
import matched_optics_v62 as m


class Matched(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.root = m.DAY/"optics-v62"
        cls.rows = list(m.read_cases(cls.root/"matched/paired.jsonl").values())
        cls.summary = m.load(cls.root/"matched/summary.json")

    def test_replay(self):
        self.assertEqual(m.encode(m.compare(self.root,True)),m.encode(self.summary))

    def test_missing_or_repeated_case(self):
        for bad in (self.rows[:-1],self.rows[:-1]+self.rows[:1]):
            with self.assertRaises(ValueError):
                m.paired(bad)

    def test_crossed_views(self):
        bad=deepcopy(self.rows)
        bad[0]["value_labels"]=not bad[0]["value_labels"]
        with self.assertRaises(ValueError):
            m.paired(bad)

    def test_single_scene_change(self):
        data=deepcopy(self.rows)
        for q in data:
            q["outputs"]["endpoints"]["formatted"]["status"]="wrong_numeric"
            q["outputs"]["optics"]["formatted"]["status"]="correct" if q["scene"]==1 else "wrong_numeric"
        for part in m.paired(data).values():
            self.assertEqual(part["net"],3)
            self.assertEqual(part["omit_one_scene"],[0,3])

    def test_rejected_checkpoint_substitution(self):
        load=m.load
        def swap(file):
            data=load(file)
            if file==m.PREVIOUS/"scores/dev.json":
                data["checkpoint"]="s008"
            return data
        with patch.object(m,"load",side_effect=swap),self.assertRaisesRegex(ValueError,"originally selected"):
            m.eligibility(self.root)

    def test_manifest_lock(self):
        with patch.object(m,"FIXED_MANIFEST","different"),self.assertRaisesRegex(ValueError,"changed inputs"):
            m.eligibility(self.root)


if __name__=="__main__":
    main()
