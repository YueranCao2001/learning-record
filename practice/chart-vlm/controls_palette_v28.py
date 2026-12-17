"""Diagnostic controls on the closed v28 screen. Never expose the reference difference."""
import argparse
from pathlib import Path

from alternate_palette_v28 import PILOT
from audit_palette_v28 import before
from build_operand_v9 import prompts
from transfer_layout_v19 import archive, check, encode, lines, read_cases, sha


def supply(row, operands):
    high,low = row["operand_labels"]
    x,y = operands
    check(type(x) is type(y) is int and x>y>=0, "invalid reads")
    ask,given,calc = prompts(high,low,row["unit"],x,y)
    check(given.endswith(ask), "v9 prompt drift")
    return given[:-len(ask)] + row["question"],calc


def questions(rows,scenes):
    images,text,links = [],[],[]
    for q in rows:
        if q["role"]!="diff":
            continue
        i,v = q["scene"],q["view"]
        scene = scenes[i-1]
        check(scene["scene"]==i and scene["question"]==q["question"] and
              scene["operands"]==q["operands"],"source drift")
        observed = scene["parent"][v]["values"]
        reads = [observed[k] for k in ("high","low")]
        self_prompt,_ = supply(q,reads)
        oracle,calc = supply(q,q["operands"])
        given = q["case_id"]+"-given"
        images.append(dict(q,case_id=given,question=oracle,condition="given"))
        used = given
        if self_prompt!=oracle:
            used = q["case_id"]+"-reads"
            images.append(dict(q,case_id=used,question=self_prompt,condition="reads"))
        series = f"v28-{i:02d}"
        links.append(dict(scene=i,view=v,series=series,original=q["case_id"],reads=reads,
                          true_operands=q["operands"],given=given,from_reads=used))
        if v=="a":
            for k,ask in (("given_text",oracle),("arithmetic",calc)):
                text.append(dict(case_id=series+"-"+k,series_id=series,condition=k,question=ask,
                                 expected=q["expected"],unit=q["unit"]))
    return images,text,links


def prepare(root,replay):
    result = before(root,True)
    check(result["may_train"] is False and sha(root/"scores/pilot.json")==PILOT,"unexpected screen")
    items = read_cases(root/"pilot/combined.jsonl")
    images,text,links = questions(items.values(),result["scenes"])
    check(len(links)==len(text)==len({q["question"] for q in text})==48 and len(images)==64,
          "unexpected paired prompts")
    design = dict(pilot=PILOT,script=sha(Path(__file__)),template=sha(Path(__file__).with_name("build_operand_v9.py")),
                  scope="Exploratory after pilot. No training or substitution for direct answers.",
                  contrast="Keep image and question. Prepend the two independent readings or true operands. "
                  "Reuse identical inputs. Compare the identical oracle wording without image and pure subtraction "
                  "once per scene. Only question (and image in visual conditions) goes to the model.",
                  links=links)
    archive(root/"pilot",{"given.jsonl":lines(images),"text.jsonl":lines(text),
                          "controls.json":encode(design)},replay)
    return design


if __name__=="__main__":
    arg = argparse.ArgumentParser(description=__doc__,allow_abbrev=False)
    arg.add_argument("--root",type=Path,required=True)
    arg.add_argument("--replay",action="store_true")
    args = arg.parse_args()
    print(len(prepare(args.root,args.replay)["links"]))
