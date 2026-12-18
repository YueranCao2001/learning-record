"""Synthetic v40 adapter integrity checks. No GPU, model or saved weights."""
import hashlib
from unittest import TestCase, main
from unittest.mock import patch

import vision_v40 as v


class VisionTests(TestCase):
    @classmethod
    def setUpClass(cls):
        cls.raw = {k:(bytes(4*m*n) if k in v.VISION and ".lora_B." in k
                      else b"\x00\x00\x80\x3f"*(m*n)) for k,(m,n) in v.SHAPES.items()}
        cls.lang = hashlib.sha256()
        for name in v.LANG:
            cls.lang.update(name.encode())
            cls.lang.update(cls.raw[name])

    def setUp(self):
        mock = patch.object(v, "PARENT_PARAMETERS", self.lang.hexdigest())
        mock.start()
        self.addCleanup(mock.stop)

    def test_only_four_visual_pairs(self):
        self.assertEqual((len(v.LANG),len(v.VISION)), (224,8))
        self.assertEqual(sum(m*n for m,n in v.VISION.values()), 196608)
        self.assertEqual(len({v._key(k) for k in v.SHAPES}), 232)
        self.assertRegex("model.visual.deepstack_merger_list.2.linear_fc2", "^"+v.TARGET_MODULES+"$")
        self.assertNotRegex("model.visual.blocks.2.mlp.linear_fc2", "^"+v.TARGET_MODULES+"$")

    def test_language_factors_immutable(self):
        data = self.raw.copy()
        name = next(iter(v.LANG))
        data[name] = bytes(len(data[name]))
        with self.assertRaisesRegex(ValueError, "language factors changed"):
            v._hashes(data,True)

    def test_require_each_b_update(self):
        before = v._hashes(self.raw,True)
        data = self.raw.copy()
        for name in v.VISION:
            if ".lora_B." in name:
                with self.assertRaisesRegex(ValueError, "zero state"):
                    v._hashes(data,False)
                data[name] = b"\x00\x00\x80\x3f" + data[name][4:]
        after = v._hashes(data,False)
        self.assertEqual(after["language"],before["language"])
        self.assertNotEqual(after["vision"],before["vision"])
        self.assertNotEqual(after["all"],before["all"])
        with self.assertRaisesRegex(ValueError,"zero state"):
            v._hashes(data,True)

    def test_missing_or_short_factor(self):
        data = self.raw.copy()
        key = next(iter(v.VISION))
        data[key] = data[key][:-4]
        with self.assertRaisesRegex(ValueError, "byte count"):
            v._hashes(data,True)
        del data[key]
        with self.assertRaisesRegex(ValueError, "missing or extra"):
            v._hashes(data,True)


if __name__=="__main__":
    main()
