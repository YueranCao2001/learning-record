"""Secondary inspection of grid-aligned answers and leave-one-scene-out sensitivity."""


def inspect_modes(by_mode, probes):
    """All treatment comparisons share a fixed ruler, even where there are no printed midpoints."""
    axis = {k: r for k, r in probes.items() if not r["value_labels"]}
    scenes = sorted({r["scene_id"] for r in axis.values()})
    if any(r["tick_step"] % 2 or r["expected"] % (r["tick_step"] // 2) == 0 for r in axis.values()):
        raise ValueError("diagnostic requires off-grid values and even spacing")
    common = [k for k in axis if all(row[k]["strict"] in ("correct", "wrong_numeric") for row in by_mode.values())]
    result = {"common_ids": common, "excluded": sorted(axis.keys() - set(common)), "modes": {}}
    for mode, rows in by_mode.items():
        marks = {"major": [], "mid": [], "between": []}
        total = 0
        for k in common:
            step, expected = axis[k]["tick_step"], axis[k]["expected"]
            answer = rows[k]["answer"]
            remainder = answer % step
            bucket = "major" if remainder == 0 else "mid" if remainder == step // 2 else "between"
            marks[bucket].append(k)
            total += abs(answer - expected) / step
        result["modes"][mode] = dict(buckets=marks, mean_error_in_original_intervals=total / len(common)
                                      if common else None)
    # Missing answers count as misses here, exactly as in the primary analysis.
    def correct(mode, omitted):
        return sum(by_mode[mode][k]["strict"] == "correct" for k in axis if axis[k]["scene_id"] != omitted)
    result["omit_scene"] = {scene: {mode: correct(mode, scene) for mode in by_mode} for scene in scenes}
    result["remaining_read_total"] = {scene: sum(r["scene_id"] != scene for r in axis.values()) for scene in scenes}
    return result
