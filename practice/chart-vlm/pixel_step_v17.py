"""Independent PNG audit of the v17 one-unit intervention before training."""
from collections import Counter


def require(ok, message):
    if not ok:
        raise ValueError(message)


def centers(image, row, plot):
    """Recover bar tops or marker centers from ink, without reading numeric labels."""
    from PIL import ImageColor

    left, top, right, bottom = plot
    ink = ImageColor.getrgb(row["color"])
    xs = [left + round((i + .5) * ((right-left)/5)) for i in range(5)]
    ys = []
    for x in xs:
        column = [y for y in range(top-7, bottom+8) if image.getpixel((x, y)) == ink]
        require(column, "missing chart ink")
        if row["chart_type"] == "bar":
            y = column[0]
            require(column == list(range(y, bottom)), "broken bar")
        else:
            # The seven-pixel-radius dot has a one-pixel contrasting outline.
            # Text sits above the dot, so use its lower edge even on labelled PNGs.
            y = column[-1] - 6
            require(all(k in column for k in range(y, y+7)), "broken marker")
        ys.append(y)
    expected = [bottom-round(value*(bottom-top)/200) for value in row["values"]]
    require(ys == expected, "ink disagrees with point coordinates")
    return list(zip(xs, ys))


def check_pair(folder, a, b, labelled):
    from PIL import Image, ImageChops, ImageDraw
    from build_difference_v3 import GEOMETRY

    size, plot, _, _ = GEOMETRY["train"]
    fields = ("indices", "color", "moving", "chart_type", "question", "tick_step")
    require(all(a[k] == b[k] for k in fields) and a["moving"] in ("high", "low"), "changed scene")
    high, low = a["indices"]
    index, sign = (high, 1) if a["moving"] == "high" else (low, -1)
    for row, gap in ((a, 9), (b, 10)):
        require(row["values"][high]-row["values"][low] == gap, "wrong numeric gap")
    require([x + (sign if i == index else 0) for i, x in enumerate(a["values"])] == b["values"],
            "unplanned point change")
    with Image.open(folder/a["image_path"]) as first, Image.open(folder/b["image_path"]) as second:
        require(first.size == second.size == size and first.mode == second.mode == "RGB", "PNG layout")
        old, new = centers(first, a, plot), centers(second, b, plot)
        dy = new[index][1] - old[index][1]
        require(-dy * sign in (1, 2), "missing one-unit movement")
        require(all(old[j] == new[j] for j in range(5) if j != index), "stationary point shifted")
        # Remove only the pixels that can plausibly change. Line charts also
        # redraw the two adjacent line segments. The rest must match exactly.
        diff = ImageChops.difference(first, second)
        require(diff.getbbox(), "no pixel change")
        draw = ImageDraw.Draw(diff)
        x, y = old[index]
        if a["chart_type"] == "bar":
            draw.rectangle((x-32, min(y, y+dy), x+32, max(y, y+dy)-1), fill=0)
        else:
            for points in (old, new):
                draw.line(points[max(0, index-1):index+2], fill=0, width=13)
                cx, cy = points[index]
                draw.rectangle((cx-7, cy-7, cx+7, cy+7), fill=0)
        if labelled:
            draw.rectangle((x-24, y-30, x+24, y+1), fill=0)
        require(not diff.getbbox(), "pixel change outside moved point and adjacent segments")
        return [y, y+dy]


def verify_pixels(folder, arms):
    result = {}
    for split, count in (("paired", 8), ("probe", 12)):
        rows = [r for r in arms[split] if r["task"] == "difference"]
        keys = {(q["scene"], q["gap"], q["value_labels"]): q for q in rows}
        expected = {(i, g, v) for i in range(1, count+1) for g in (9, 10) for v in (False, True)}
        require(len(keys) == len(rows) and set(keys) == expected, "incomplete scene grid")
        scenes = []
        for i in range(1, count+1):
            coords = [check_pair(folder, keys[i, 9, v], keys[i, 10, v], v) for v in (False, True)]
            require(coords[0] == coords[1], "annotations displaced target")
            before, after = coords[0]
            scenes.append(dict(scene=i, y9=before, y10=after, dy=after-before))
        result[split] = dict(scenes=scenes, movement_px=dict(Counter(str(abs(s["dy"])) for s in scenes)))
    return result
