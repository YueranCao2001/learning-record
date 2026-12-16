"""Check one existing integer response against the original chart pixels. No references."""
import argparse
import json
from pathlib import Path

from score_pixels_v11 import select_answer


def verify_image(image,question,font,answer,unit):
    from read_pixels_v11 import read_difference
    if type(answer) is not int or not isinstance(unit,str) or not unit.strip():
        raise ValueError("expected an integer model answer and nonempty unit")
    direct = dict(answer=answer,unit=unit)
    evidence = read_difference(image,question,font)
    # Only the higher-first, positive differences used in this trial are supported.
    if evidence["answer"] is not None and evidence["answer"]<=0:
        evidence = dict(answer=None,reason="expected_higher_first")
    value,symbol,accepted = select_answer(dict(observed=answer,observed_unit=unit),evidence)
    status = ("corrected" if value!=answer else "confirmed") if accepted else "unchanged"
    result = dict(model=direct,verification=status,final=dict(answer=value,unit=symbol),evidence=evidence)
    if not accepted:
        result["reason"] = evidence.get("reason","model_unit_disagrees")
    return result


if __name__=="__main__":
    from PIL import Image
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image",type=Path,required=True)
    parser.add_argument("--question",required=True)
    parser.add_argument("--font",type=Path,required=True)
    parser.add_argument("--model-answer",type=int,required=True)
    parser.add_argument("--model-unit",required=True)
    args = parser.parse_args()
    with Image.open(args.image) as image:
        if image.format!="PNG" or image.mode!="RGB":
            parser.error("expected a lossless RGB PNG")
        result = verify_image(image,args.question,args.font,args.model_answer,args.model_unit)
    print(json.dumps(result,ensure_ascii=False,indent=2))
