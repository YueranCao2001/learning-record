"""Authorization and provenance tests. No real transfer panel is opened."""
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import transfer_guard_v24 as guard
import transfer_residual_v25 as v25
from transfer_layout_v19 import RULES


def development():
    changes = {k:dict(passed=True) for k in RULES}
    return dict(candidate="residual", may_check_transfer=True,
                original=dict(checks=dict(residual=dict(eligible=True, changes=changes))),
                protection=dict(base=dict(highest=4), residual=dict(schema=23, highest=4)),
                adapters=dict(parent=v25.load(v25.GUARD_PLAN)["parent"],
                              residual={"adapter_model.safetensors":"a"*64,
                                        "adapter_config.json":"b"*64}))


class ResidualTransferTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)/"residual-v25"
        self.old = self.root.parent/"guard-v24"
        for folder in (self.root,self.old):
            (folder/"scores").mkdir(parents=True)
        self.previous = dict(candidate="guard", may_check_transfer=False, plan=v25.GUARD_PIN)
        self.save(self.old, self.previous)
        self.save(self.root, development())

    def save(self, root, report):
        (root/"scores/dev.json").write_bytes(v25.encode(report))

    def blocked(self, message):
        with patch.object(v25,"design") as assign, patch.object(v25,"render_panel") as render, \
                self.assertRaisesRegex(ValueError,message):
            v25.panel(self.root,Path("font"))
        assign.assert_not_called()
        render.assert_not_called()
        self.assertFalse((self.root/"transfer").exists())

    def test_guard_must_be_rejected(self):
        self.assertEqual(v25.rejected(self.root),self.old)
        for change in (dict(candidate="plain"),dict(may_check_transfer=True),dict(may_check_transfer=0)):
            self.save(self.old,dict(self.previous,**change))
            self.blocked("v24 must have failed")
        self.save(self.old,dict(self.previous,plan="0"*64))
        self.blocked("v24 plan drift")

    def test_refuse_previously_exposed_transfer(self):
        for name in ("scores/transfer.json", "scores/transfer.jsonl", "scores/triad.json", "transfer"):
            with self.subTest(name=name):
                path = self.old/name
                path.touch()
                self.blocked("already opened")
                path.unlink()

    def test_residual_only(self):
        for candidate in ("guard","parent","plain"):
            self.save(self.root,dict(development(),candidate=candidate))
            self.blocked("transfer locked")
        self.save(self.root,dict(development(),may_check_transfer=False))
        self.blocked("transfer locked")
        q = development()
        q["original"]["checks"]["residual"]["changes"]["read.answer_correct"]["passed"] = False
        self.save(self.root,q)
        self.blocked("development failed")
        q = development()
        q["protection"]["residual"]["schema"] = 22
        self.save(self.root,q)
        self.blocked("protections failed")

    def test_replay_precedes_design(self):
        report = development()
        report["adapters"]["residual"]["adapter_config.json"] = "c"*64
        replay = Mock(return_value=report)
        with patch.dict(sys.modules, {"residual_v25":SimpleNamespace(development=replay)}):
            self.blocked("development drift")
        replay.assert_called_once_with(self.root,True)

    def test_frozen_inputs_and_sibling_manifest(self):
        self.assertIs(v25.design,guard.design)
        self.assertIs(v25.render_panel,guard.render_panel)
        expected = v25.load(v25.GUARD_PLAN)["manifest"]
        manifest = self.old/"data/manifest.jsonl"
        real_sha = v25.sha
        def digest(path):
            return expected if path==manifest else real_sha(path)
        replay = Mock(return_value=development())
        with patch.dict(sys.modules,{"residual_v25":SimpleNamespace(development=replay)}), \
                patch.object(v25,"sha",side_effect=digest), \
                patch.object(v25,"read",side_effect=lambda f:[f]):
            prior, train, meta = v25.inputs(self.root)
        self.assertEqual(prior,[*v25.history(),manifest])
        self.assertEqual(train,[*v25.parent_pools(),manifest])
        self.assertEqual(meta["training"],{"manifest.jsonl":expected})
        self.assertEqual(meta["candidate"],"residual")
        self.assertEqual(meta["adapter"],development()["adapters"]["residual"])

    def test_scoring_does_not_override_the_veto(self):
        report = dict(may_check_reload=False)
        for replay in (False,True):
            with patch.object(v25,"run_panel",return_value=report) as run, \
                    patch.object(v25,"read",return_value=[]), \
                    patch("audit_triad_v23.summarize",return_value={}), \
                    patch.object(v25,"archive") as archive:
                self.assertIs(v25.score(self.root,{},replay),report)
                run.assert_called_once_with(self.root,{},replay,"residual")
                archive.assert_called_once_with(self.root/"scores",{"triad.json":v25.encode({})},replay)
        with self.assertRaisesRegex(ValueError,"transfer failed"):
            v25.reload_check(self.root,report,True)
        with self.assertRaisesRegex(ValueError,"reload failed"):
            v25.regression(self.root,dict(may_check_regression=False),True)


if __name__ == "__main__":
    unittest.main()
