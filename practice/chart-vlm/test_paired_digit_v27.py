"""All fixtures here are synthetic. Do not open a real panel."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import paired_digit_v27 as p


def cases():
    result = {}
    for scene in range(1,17):
        for flag in (False,True):
            for role in ("hl","hm","ml","h","m","l"):
                key = f"{scene}-{flag}-{role}"
                result[key] = dict(scene=scene,case_id=key,value_labels=flag,role=role,
                                   image_sha256=f"{scene}-{flag}",image_path=f"images/{scene}-{flag}.png",
                                   task="read" if len(role)==1 else "difference")
    return result


def item(i,x,*values):
    outputs = {}
    for m,v in zip(p.ARMS,values,strict=True):
        outputs[m] = dict(formatted=dict(observed=v,unit_correct=True,
                                         status="correct" if v==x else "wrong"))
    return dict(case_id=str(i),value_labels=False,expected=x,tick_step=10,outputs=outputs)


class DiagnosticTests(unittest.TestCase):
    def test_gate_before_panel(self):
        with TemporaryDirectory() as tmp, patch.object(p,"panel") as panel:
            root = Path(tmp)
            with self.assertRaisesRegex(ValueError,"locked"):
                p.prepare(root,create=True)
            panel.assert_not_called()
            self.assertFalse((root/"transfer").exists())

    def test_manifest_order_and_replay(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            manifest = root/"transfer/data"
            report = dict(candidate="digit",transfer_checks=dict(axis=True,labels=True,probes=False))
            p.archive(root/"scores",{"transfer.json":p.encode(report)},False)
            p.archive(manifest,{p.MANIFEST:p.lines(cases().values())},False)
            (manifest/"images").mkdir()
            with patch.object(p,"panel",return_value={}),patch.object(p,"score",return_value=report):
                p.prepare(root,create=True)
                subset = manifest/p.READS
                expected = [q for q in cases().values() if q["task"]=="read"]
                self.assertEqual(len(expected),96)
                self.assertEqual(p.read(subset),expected)
                p.prepare(root,replay=True)
                subset.write_bytes(p.lines(reversed(expected)))
                with self.assertRaisesRegex(ValueError,"replay mismatch"):
                    p.prepare(root,replay=True)

    def test_select_requires_complete_grid(self):
        q = cases()
        q["1-False-h"]["role"] = "l"
        with self.assertRaisesRegex(ValueError,"incomplete"):
            p.select(q)

    def test_retention_separates_new_hits(self):
        rows = [item(1,80,79,80,81,80),item(2,89,89,88,89,90),
                item(3,100,None,100,100,100),item(4,101,101,110,111,101)]
        annotated = p.annotate(rows,[dict(expected=80,values=[80,89])])
        group = p.group(annotated)
        self.assertEqual(group["parent_correct"]["correct"],dict(base=0,parent=2,plain=1,digit=2))
        self.assertEqual(group["parent_wrong"]["plain_to_digit"]["gained_ids"],["4"])
        self.assertEqual(group["parent_wrong"]["plain_to_digit"]["lost_ids"],["2"])
        self.assertEqual(group["plain_to_digit"]["net"],1)
        self.assertEqual(group["above_eight"]["n"],3)
        self.assertEqual(group["by_band"]["above_10"]["n"],1)
        self.assertEqual(group["by_training"]["target"]["n"],1)
        self.assertEqual(group["by_training"]["background_only"]["n"],1)
        self.assertEqual(group["by_training"]["absent"]["n"],2)
        self.assertEqual(group["by_last_digit"]["3"]["n"],0)

    def test_repetition_and_invalid_digits(self):
        rows = [item(1,93,93,True,83,94),item(2,93,None,93,93,93)]
        rows[1]["outputs"]["digit"]["formatted"].update(status="wrong_unit",unit_correct=False)
        rows += [dict(q,case_id=q["case_id"]+"b",value_labels=True) for q in rows]
        group = p.group(p.annotate(rows,[]))
        self.assertEqual(group["repeated_value"]["n"],4)
        self.assertEqual(group["errors"]["plain"]["last_digit_correct"],4)
        self.assertEqual(group["errors"]["digit"]["last_digit_only_wrong"],2)
        self.assertEqual(group["errors"]["digit"]["invalid_or_wrong_unit"],2)
        self.assertEqual(group["errors"]["parent"]["valid_integer_and_unit"],2)
        rows[0]["outputs"]["parent"]["formatted"]["status"] = "correct"
        with self.assertRaisesRegex(ValueError,"strict score"):
            p.annotate(rows,[])

    def test_diagnostic_prompt_lengths_must_match(self):
        adapters = {name:dict(**{"adapter_model.safetensors":name}) for name in p.ARMS[1:]}
        q = cases()
        def results(folder,inputs,ref,adapter,path):
            size = 1 if folder.name=="parent" else 2
            return {},{k:size for k in inputs},{}
        decision = dict(adapter=adapters["digit"],runs=dict(base={},digit={}))
        with patch.object(p,"load",return_value=dict(adapters=adapters)), \
                patch.object(p,"read_run",side_effect=results), \
                self.assertRaisesRegex(ValueError,"prompt length"):
            p.pair(Path("."),q,p.select(q),decision)


if __name__=="__main__":
    unittest.main()
