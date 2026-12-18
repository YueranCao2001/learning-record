"""The two runs use identical triplets of losses. Only the ordering of chart steps changes."""
from random import Random

from transfer_layout_v19 import check

ARMS = ("shuffled","sequence")


def chart_order(n,seed,arm):
    """Permute scenes within each height so both arms share the same level at every step."""
    check(arm in ARMS and n>=6 and n%2==0,"wrong arm or scene count")
    rng=Random(seed)
    ids=list(range(1,n+1))
    rng.shuffle(ids)
    directions=[1,-1]*(n//2)
    rng.shuffle(directions)
    # Reorder two of the three heights, rejecting consecutive repeated scenes.
    for _ in range(100):
        orders=[ids,ids[:],ids[:]]
        if arm=="shuffled":
            rng.shuffle(orders[1])
            rng.shuffle(orders[2])
        result=[(orders[k][j],k) for j,d in enumerate(directions)
                for k in ((0,1,2) if d==1 else (2,1,0))]
        if arm=="sequence" or all(a[0]!=b[0] for a,b in zip(result,result[1:])):
            return result
    raise ValueError("could not isolate neighbouring chart steps")


def schedule(rows,plan,arm):
    blocks={}
    for i in range(0,len(rows),3):
        group=rows[i:i+3]
        key=group[0]["scene"],group[0]["level"]
        check([q["role"] for q in group]==["inside","tick","diff"] and key not in blocks and
              all((q["scene"],q["level"])==key and q["image_sha256"]==group[0]["image_sha256"]
                  for q in group),"split training block")
        blocks[key]=group
    order=chart_order(len(rows)//9,plan["seed"],arm)
    check(len(order)==len(blocks)==plan["steps"] and set(order)==set(blocks),"training coverage drift")
    for key in order:
        yield 1,blocks[key]
