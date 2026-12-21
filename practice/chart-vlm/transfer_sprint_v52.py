"""Replay the selected chart adapter only. Keep the v51 sampling and all vetoes.

Use the first feasible interval count, always keeping 14 pixels per interval.
On tall plots align title and unit side by side. Once the top clearance runs
out, extend the bottom by the exact number of added intervals.
"""
import argparse
from collections import Counter
from functools import lru_cache
from hashlib import sha256
from itertools import combinations, product
from pathlib import Path
from random import Random
import re

import transfer_recall_v51 as v51
from transfer_recall_v51 import (
    MANIFEST, P, DAY, SIZE, SCENES, SEED, XS, TEMPLATES, archive, authorize, check, cooccurrences, encode,
    gap, lines, load, options, place_unit, rank_order, read, regression, relation,
    reload_check, run_panel, sha, translated, verify_font, pool_audit,
)
from score_sprint_v52 import ORDER, STOPS, development, plan_file


V51=DAY/"recall-v51"
INTERVALS=tuple(range(24,36))
PREFIXES={
    "mix-v52":"瑞辰 春河 风林 竹峰 梅林",
    "scale-v53":"龙川 枫岚 嘉兴 凌河 楚云",
    "final-v54":"安澜 青晖 望山 云春 雨林",
}
SUFFIXES="店馆站坊铺城厂区仓社庭村所苑园楼"
TITLES=("各店布袋销量","各馆导览图份数","各站候车人数","各坊糕点销量",
        "各铺明信片销量","各城展位个数","各厂产品入库量","各区报名人数",
        "各仓水杯库存量","各社海报发行量","各庭展品数量","各村茶叶销量",
        "各所资料领取量","各苑入场票数","各园作品数量","各楼餐盒领取量")

# The files opened by the complete v51 replay plus all imported upstream
# scripts and previously pinned evidence. Revalidate the set by content on
# every invocation. Run transfer_recall_v51.py --replay for the full audit.
HISTORY_SHA="35fb0a0f5188f31c56c4034f719548c09f4e5d83a81e712b631cc6e8084b10c6"
HISTORY_FILES="""adjacent-plan-v41.json
anchor-plan-v47.json
audit_motion_v5.py
audit_triad_v23.py
build_adjacent_v41.py
build_annotation_audit.py
build_axis_v26.py
build_balanced_v4.py
build_borrow_v33.py
build_confirmation_data.py
build_dense_v44.py
build_density_v12.py
build_dev.py
build_difference_v2.py
build_difference_v3.py
build_digit_v27.py
build_dual_v15.py
build_evidence_v42.py
build_fresh_v4.py
build_fresh_v5.py
build_gap_dev.py
build_gap_v43.py
build_guard_v24.py
build_half_v32.py
build_halfstep_v8.py
build_layout_v18.py
build_matched_gap.py
build_mid_v50.py
build_motion_v5.py
build_offgrid_difference.py
build_offset.py
build_operand_v9.py
build_paired_v34.py
build_pairs_v49.py
build_palette_v28.py
build_panel_v12.py
build_point_dev.py
build_point_train.py
build_point_v18.py
build_prompt_v10.py
build_ratio_v14.py
build_release_data.py
build_ruler_v35.py
build_scale_v46.py
build_sequence_v39.py
build_shift_v31.py
build_short_contrast.py
build_step_v17.py
build_stop_v7.py
build_ticks_v38.py
build_transfer_v6.py
build_triad_v23.py
build_triangle_v11.py
build_unit_shift.py
build_views_v16.py
check_neighbour_v4.py
compare_release.py
contrast-plan-v48.json
contrasts_v14.py
dense-plan-v44.json
difference-protocol-v2.json
format_chart_output.py
gap-plan-v43.json
history_v41.py
mask-plan-v6.json
mid-plan-v50.json
pairs-plan-v49.json
pixels_margin_v30.py
point_metrics.py
point_overlap_v40.py
preflight_independent.py
probe_layout_v19.py
probe_ratio_v14.py
project-plan-v45.json
range_ruler_v35.py
recall-plan-v51.json
release-protocol-v1.json
response-plan-v4.json
results/2026-12-08/open-baseline/manifest.jsonl
results/2026-12-08/release/confirmation-base-run-receipt.json
results/2026-12-08/release/confirmation-freeze.json
results/2026-12-08/release/confirmation-manifest.jsonl
results/2026-12-08/release/holdout-manifest.jsonl
results/2026-12-08/release/train-manifest.jsonl
results/2026-12-09/annotation-audit/manifest.jsonl
results/2026-12-10/offgrid-difference/data-receipt.json
results/2026-12-10/offgrid-difference/manifest.jsonl
results/2026-12-14/diagnosis/inputs/manifest.jsonl
results/2026-12-14/v2/data/dev/manifest.jsonl
results/2026-12-14/v2/data/dev/probes.jsonl
results/2026-12-14/v2/data/holdout/manifest.jsonl
results/2026-12-14/v2/data/holdout/probes.jsonl
results/2026-12-14/v2/data/train/manifest.jsonl
results/2026-12-14/v3-gap/data/fresh/manifest.jsonl
results/2026-12-14/v3-gap/data/fresh/probes.jsonl
results/2026-12-14/v3-gap/data/train/control-aux.jsonl
results/2026-12-14/v3-gap/data/train/manifest.jsonl
results/2026-12-14/v3-gap/data/train/operands-aux.jsonl
results/2026-12-14/v3-point-train/data/distractor-01.jsonl
results/2026-12-14/v3-point-train/data/distractor-02.jsonl
results/2026-12-14/v3-point-train/data/distractor-03.jsonl
results/2026-12-14/v3-point-train/data/distractor-04.jsonl
results/2026-12-14/v3-point-train/data/palette-01.jsonl
results/2026-12-14/v3-point-train/data/palette-02.jsonl
results/2026-12-14/v3-point-train/data/palette-03.jsonl
results/2026-12-14/v3-point-train/data/palette-04.jsonl
results/2026-12-14/v3-points/data/manifest.jsonl
results/2026-12-14/v3-points/data/probes.jsonl
results/2026-12-14/v3/data/dev/manifest.jsonl
results/2026-12-14/v3/data/dev/probes.jsonl
results/2026-12-14/v3/data/holdout/manifest.jsonl
results/2026-12-14/v3/data/holdout/probes.jsonl
results/2026-12-14/v3/data/train/control-aux.jsonl
results/2026-12-14/v3/data/train/manifest.jsonl
results/2026-12-14/v3/data/train/operands-aux.jsonl
results/2026-12-14/v3/dev/base/predictions.jsonl
results/2026-12-14/v3/dev/base/run-receipt.json
results/2026-12-16/contrast/data/below.jsonl
results/2026-12-16/contrast/data/boundary.jsonl
results/2026-12-16/contrast/data/halves.jsonl
results/2026-12-16/contrast/data/uniform.jsonl
results/2026-12-16/density-v12/data/both.jsonl
results/2026-12-16/density-v12/data/control.jsonl
results/2026-12-16/density-v12/data/ten.jsonl
results/2026-12-16/density-v12/data/twenty.jsonl
results/2026-12-16/dual-v15/data/dual.jsonl
results/2026-12-16/dual-v15/data/hint.jsonl
results/2026-12-16/dual-v15/data/probe.jsonl
results/2026-12-16/dual-v15/data/repeat.jsonl
results/2026-12-16/dual-v15/data/revisit.jsonl
results/2026-12-16/dual-v15/wording/data/manifest.jsonl
results/2026-12-16/fresh-v4/data/holdout/manifest.jsonl
results/2026-12-16/fresh-v4/data/holdout/probes.jsonl
results/2026-12-16/fresh-v5/data/holdout/manifest.jsonl
results/2026-12-16/fresh-v5/data/holdout/probes.jsonl
results/2026-12-16/independent/base/predictions.jsonl
results/2026-12-16/independent/base/run-receipt.json
results/2026-12-16/local-gaps-v8/data/manifest.jsonl
results/2026-12-16/mask-v6/train/full/train-receipt.json
results/2026-12-16/mixed-v11/data/manifest.jsonl
results/2026-12-16/motion-v5/data/manifest.jsonl
results/2026-12-16/motion-v5/independent/base/predictions.jsonl
results/2026-12-16/motion-v5/independent/base/run-receipt.json
results/2026-12-16/operand-v9/visual/base/run-receipt.json
results/2026-12-16/panel-v10/data/combined.jsonl
results/2026-12-16/panel-v11/data/combined.jsonl
results/2026-12-16/panel-v12/data/combined.jsonl
results/2026-12-16/panel-v7/data/combined.jsonl
results/2026-12-16/panel-v8/data/combined.jsonl
results/2026-12-16/panel-v9/data/visual.jsonl
results/2026-12-16/point-v18/data/difference.jsonl
results/2026-12-16/point-v18/data/mixed.jsonl
results/2026-12-16/point-v18/data/point.jsonl
results/2026-12-16/point-v18/data/probe.jsonl
results/2026-12-16/point-v18/data/readback.jsonl
results/2026-12-16/point-v18/layout/data/manifest.jsonl
results/2026-12-16/prompt-v10/naming/data/combined.jsonl
results/2026-12-16/ratio-v14/data/balanced.jsonl
results/2026-12-16/ratio-v14/data/control.jsonl
results/2026-12-16/ratio-v14/data/probe.jsonl
results/2026-12-16/ratio-v14/swap/combined.jsonl
results/2026-12-16/response-v4/data/half.jsonl
results/2026-12-16/response-v4/data/manifest.jsonl
results/2026-12-16/response-v4/follow/train/names/train-receipt.json
results/2026-12-16/response-v4/independent/base/predictions.jsonl
results/2026-12-16/response-v4/independent/base/run-receipt.json
results/2026-12-16/response-v4/neighbour/manifest.jsonl
results/2026-12-16/response-v4/train/pretty/train-receipt.json
results/2026-12-16/spread-v7/data/manifest.jsonl
results/2026-12-16/step-v17/data/paired.jsonl
results/2026-12-16/step-v17/data/probe.jsonl
results/2026-12-16/step-v17/data/repeat.jsonl
results/2026-12-16/step-v17/shift/data/manifest.jsonl
results/2026-12-16/transfer-v6/data/combined.jsonl
results/2026-12-16/trio/data/matched.jsonl
results/2026-12-16/views-v16/data/fixed.jsonl
results/2026-12-16/views-v16/data/probe.jsonl
results/2026-12-16/views-v16/data/switch.jsonl
results/2026-12-16/views-v16/partial/data/manifest.jsonl
results/2026-12-17/axis-v26/data/axis.jsonl
results/2026-12-17/axis-v26/data/repeat.jsonl
results/2026-12-17/axis-v26/transfer/data/combined.jsonl
results/2026-12-17/borrow-v33/data/manifest.jsonl
results/2026-12-17/borrow-v33/data/probe.jsonl
results/2026-12-17/borrow-v33/legacy/data/requests.jsonl
results/2026-12-17/borrow-v33/transfer/data/combined.jsonl
results/2026-12-17/borrow-v33/transfer/data/requests.jsonl
results/2026-12-17/digit-v27/data/manifest.jsonl
results/2026-12-17/digit-v27/transfer/data/combined.jsonl
results/2026-12-17/guard-v24/data/manifest.jsonl
results/2026-12-17/half-v32/data/manifest.jsonl
results/2026-12-17/half-v32/data/probe.jsonl
results/2026-12-17/half-v32/pixel/data/manifest.jsonl
results/2026-12-17/half-v32/transfer/data/combined.jsonl
results/2026-12-17/layer-v21/transfer/data/combined.jsonl
results/2026-12-17/layout-v19/data/repeat.jsonl
results/2026-12-17/layout-v19/data/shift.jsonl
results/2026-12-17/layout-v19/probe/data/manifest.jsonl
results/2026-12-17/margin-v30/data/manifest.jsonl
results/2026-12-17/margin-v30/transfer/data/combined.jsonl
results/2026-12-17/pair-v20/data/pair.jsonl
results/2026-12-17/pair-v20/data/repeat.jsonl
results/2026-12-17/pair-v20/transfer/data/combined.jsonl
results/2026-12-17/palette-v28/alternate/combined.jsonl
results/2026-12-17/palette-v28/data/palette.jsonl
results/2026-12-17/palette-v28/data/plain.jsonl
results/2026-12-17/palette-v28/pilot/combined.jsonl
results/2026-12-17/palette-v28/pilot/given.jsonl
results/2026-12-17/residual-v25/scale/data/combined.jsonl
results/2026-12-17/residual-v25/transfer/data/combined.jsonl
results/2026-12-17/shift-v31/data/manifest.jsonl
results/2026-12-17/teacher-v29/data/manifest.jsonl
results/2026-12-17/teacher-v29/transfer/data/combined.jsonl
results/2026-12-17/triad-v23/data/cross.jsonl
results/2026-12-17/triad-v23/data/triad.jsonl
results/2026-12-17/triad-v23/transfer/data/combined.jsonl
results/2026-12-18/balance-v36/transfer/data/combined.jsonl
results/2026-12-18/paired-v34/data/manifest.jsonl
results/2026-12-18/paired-v34/data/probe.jsonl
results/2026-12-18/paired-v34/extent/data/probe.jsonl
results/2026-12-18/paired-v34/transfer/data/combined.jsonl
results/2026-12-18/ruler-v35/data/manifest.jsonl
results/2026-12-18/ruler-v35/dev/ruler/predictions.jsonl
results/2026-12-18/ruler-v35/dev/ruler/run-receipt.json
results/2026-12-18/ruler-v35/range/data/manifest.jsonl
results/2026-12-18/ruler-v35/scores/dev.json
results/2026-12-18/ruler-v35/scores/transfer.json
results/2026-12-18/ruler-v35/train/ruler/train-receipt.json
results/2026-12-18/ruler-v35/transfer/data/combined.jsonl
results/2026-12-18/sequence-v39/data/manifest.jsonl
results/2026-12-18/sequence-v39/diagnostic/data/manifest.jsonl
results/2026-12-18/splice-v37/pixel-pair/data/combined.jsonl
results/2026-12-18/splice-v37/transfer/data/combined.jsonl
results/2026-12-18/ticks-v38/data/repeat.jsonl
results/2026-12-18/ticks-v38/data/ticks.jsonl
results/2026-12-18/ticks-v38/diagnostic/data/combined.jsonl
results/2026-12-18/ticks-v38/movement/data/manifest.jsonl
results/2026-12-18/vision-v40/diagnostic/data/manifest.jsonl
results/2026-12-18/vision-v40/scores/dev.json
results/2026-12-18/vision-v40/scores/transfer.json
results/2026-12-18/vision-v40/scores/transfer.jsonl
results/2026-12-18/vision-v40/scores/triad.json
results/2026-12-18/vision-v40/transfer/base/predictions.jsonl
results/2026-12-18/vision-v40/transfer/base/run-receipt.json
results/2026-12-18/vision-v40/transfer/data/audit.json
results/2026-12-18/vision-v40/transfer/data/combined.jsonl
results/2026-12-18/vision-v40/transfer/vision/predictions.jsonl
results/2026-12-18/vision-v40/transfer/vision/run-receipt.json
results/2026-12-21/adjacent-v41/data/audit.json
results/2026-12-21/adjacent-v41/data/manifest.jsonl
results/2026-12-21/adjacent-v41/scores/study.json
results/2026-12-21/anchor-v47/dev/s008/predictions.jsonl
results/2026-12-21/anchor-v47/dev/s008/run-receipt.json
results/2026-12-21/anchor-v47/dev/s024/predictions.jsonl
results/2026-12-21/anchor-v47/dev/s024/run-receipt.json
results/2026-12-21/anchor-v47/dev/s048/predictions.jsonl
results/2026-12-21/anchor-v47/dev/s048/run-receipt.json
results/2026-12-21/anchor-v47/scores/checkpoints.json
results/2026-12-21/anchor-v47/scores/checkpoints.jsonl
results/2026-12-21/anchor-v47/scores/dev.json
results/2026-12-21/anchor-v47/train/s008/train-receipt.json
results/2026-12-21/anchor-v47/train/s024/train-receipt.json
results/2026-12-21/anchor-v47/train/s048/train-receipt.json
results/2026-12-21/contrast-v48/dev/contrast/predictions.jsonl
results/2026-12-21/contrast-v48/dev/contrast/run-receipt.json
results/2026-12-21/contrast-v48/dev/s016/predictions.jsonl
results/2026-12-21/contrast-v48/dev/s016/run-receipt.json
results/2026-12-21/contrast-v48/dev/s064/predictions.jsonl
results/2026-12-21/contrast-v48/dev/s064/run-receipt.json
results/2026-12-21/contrast-v48/regression/v3/predictions.jsonl
results/2026-12-21/contrast-v48/regression/v3/run-receipt.json
results/2026-12-21/contrast-v48/regression/v4/predictions.jsonl
results/2026-12-21/contrast-v48/regression/v4/run-receipt.json
results/2026-12-21/contrast-v48/regression/v5/predictions.jsonl
results/2026-12-21/contrast-v48/regression/v5/run-receipt.json
results/2026-12-21/contrast-v48/repeat/predictions.jsonl
results/2026-12-21/contrast-v48/repeat/run-receipt.json
results/2026-12-21/contrast-v48/scores/checkpoints.json
results/2026-12-21/contrast-v48/scores/checkpoints.jsonl
results/2026-12-21/contrast-v48/scores/dev.json
results/2026-12-21/contrast-v48/scores/dev.jsonl
results/2026-12-21/contrast-v48/scores/regression.json
results/2026-12-21/contrast-v48/scores/reload.json
results/2026-12-21/contrast-v48/scores/transfer.json
results/2026-12-21/contrast-v48/scores/transfer.jsonl
results/2026-12-21/contrast-v48/scores/triad.json
results/2026-12-21/contrast-v48/scores/v3-gaps.jsonl
results/2026-12-21/contrast-v48/scores/v3.json
results/2026-12-21/contrast-v48/scores/v3.jsonl
results/2026-12-21/contrast-v48/scores/v4-gaps.jsonl
results/2026-12-21/contrast-v48/scores/v4.json
results/2026-12-21/contrast-v48/scores/v4.jsonl
results/2026-12-21/contrast-v48/scores/v5-gaps.jsonl
results/2026-12-21/contrast-v48/scores/v5.json
results/2026-12-21/contrast-v48/scores/v5.jsonl
results/2026-12-21/contrast-v48/train/contrast/train-receipt.json
results/2026-12-21/contrast-v48/train/s016/train-receipt.json
results/2026-12-21/contrast-v48/train/s064/train-receipt.json
results/2026-12-21/contrast-v48/transfer/base/predictions.jsonl
results/2026-12-21/contrast-v48/transfer/base/run-receipt.json
results/2026-12-21/contrast-v48/transfer/contrast/predictions.jsonl
results/2026-12-21/contrast-v48/transfer/contrast/run-receipt.json
results/2026-12-21/contrast-v48/transfer/data/audit.json
results/2026-12-21/contrast-v48/transfer/data/combined.jsonl
results/2026-12-21/dense-v44/data/audit.json
results/2026-12-21/dense-v44/data/manifest.jsonl
results/2026-12-21/dense-v44/dev/s032/predictions.jsonl
results/2026-12-21/dense-v44/dev/s032/run-receipt.json
results/2026-12-21/dense-v44/dev/s064/predictions.jsonl
results/2026-12-21/dense-v44/dev/s064/run-receipt.json
results/2026-12-21/dense-v44/scores/checkpoints.json
results/2026-12-21/dense-v44/scores/checkpoints.jsonl
results/2026-12-21/dense-v44/scores/dev.json
results/2026-12-21/dense-v44/train/s032/train-receipt.json
results/2026-12-21/dense-v44/train/s064/train-receipt.json
results/2026-12-21/evidence-v42/data/audit.json
results/2026-12-21/evidence-v42/data/manifest.jsonl
results/2026-12-21/evidence-v42/scores/study.json
results/2026-12-21/gap-v43/data/audit.json
results/2026-12-21/gap-v43/data/manifest.jsonl
results/2026-12-21/gap-v43/dev/gap/predictions.jsonl
results/2026-12-21/gap-v43/dev/gap/run-receipt.json
results/2026-12-21/gap-v43/dev/s016/predictions.jsonl
results/2026-12-21/gap-v43/dev/s016/run-receipt.json
results/2026-12-21/gap-v43/dev/s064/predictions.jsonl
results/2026-12-21/gap-v43/dev/s064/run-receipt.json
results/2026-12-21/gap-v43/dev/s128/predictions.jsonl
results/2026-12-21/gap-v43/dev/s128/run-receipt.json
results/2026-12-21/gap-v43/dev/s256/predictions.jsonl
results/2026-12-21/gap-v43/dev/s256/run-receipt.json
results/2026-12-21/gap-v43/scores/checkpoints.json
results/2026-12-21/gap-v43/scores/checkpoints.jsonl
results/2026-12-21/gap-v43/scores/dev.json
results/2026-12-21/gap-v43/scores/dev.jsonl
results/2026-12-21/gap-v43/scores/transfer.json
results/2026-12-21/gap-v43/scores/transfer.jsonl
results/2026-12-21/gap-v43/scores/triad.json
results/2026-12-21/gap-v43/train/gap/train-receipt.json
results/2026-12-21/gap-v43/train/s016/train-receipt.json
results/2026-12-21/gap-v43/train/s064/train-receipt.json
results/2026-12-21/gap-v43/train/s128/train-receipt.json
results/2026-12-21/gap-v43/train/s256/train-receipt.json
results/2026-12-21/gap-v43/transfer/base/predictions.jsonl
results/2026-12-21/gap-v43/transfer/base/run-receipt.json
results/2026-12-21/gap-v43/transfer/data/audit.json
results/2026-12-21/gap-v43/transfer/data/combined.jsonl
results/2026-12-21/gap-v43/transfer/gap/predictions.jsonl
results/2026-12-21/gap-v43/transfer/gap/run-receipt.json
results/2026-12-21/mid-v50/data/audit.json
results/2026-12-21/mid-v50/data/manifest.jsonl
results/2026-12-21/mid-v50/dev/mid/predictions.jsonl
results/2026-12-21/mid-v50/dev/mid/run-receipt.json
results/2026-12-21/mid-v50/dev/s066/predictions.jsonl
results/2026-12-21/mid-v50/dev/s066/run-receipt.json
results/2026-12-21/mid-v50/dev/s132/predictions.jsonl
results/2026-12-21/mid-v50/dev/s132/run-receipt.json
results/2026-12-21/mid-v50/dev/s198/predictions.jsonl
results/2026-12-21/mid-v50/dev/s198/run-receipt.json
results/2026-12-21/mid-v50/dev/s264/predictions.jsonl
results/2026-12-21/mid-v50/dev/s264/run-receipt.json
results/2026-12-21/mid-v50/scores/checkpoints.json
results/2026-12-21/mid-v50/scores/checkpoints.jsonl
results/2026-12-21/mid-v50/scores/dev.json
results/2026-12-21/mid-v50/scores/dev.jsonl
results/2026-12-21/mid-v50/scores/transfer.json
results/2026-12-21/mid-v50/scores/transfer.jsonl
results/2026-12-21/mid-v50/scores/triad.json
results/2026-12-21/mid-v50/train/mid/train-receipt.json
results/2026-12-21/mid-v50/train/s066/train-receipt.json
results/2026-12-21/mid-v50/train/s132/train-receipt.json
results/2026-12-21/mid-v50/train/s198/train-receipt.json
results/2026-12-21/mid-v50/train/s264/train-receipt.json
results/2026-12-21/mid-v50/transfer/base/predictions.jsonl
results/2026-12-21/mid-v50/transfer/base/run-receipt.json
results/2026-12-21/mid-v50/transfer/data/audit.json
results/2026-12-21/mid-v50/transfer/data/combined.jsonl
results/2026-12-21/mid-v50/transfer/mid/predictions.jsonl
results/2026-12-21/mid-v50/transfer/mid/run-receipt.json
results/2026-12-21/pairs-v49/data/audit.json
results/2026-12-21/pairs-v49/data/manifest.jsonl
results/2026-12-21/pairs-v49/dev/s064/predictions.jsonl
results/2026-12-21/pairs-v49/dev/s064/run-receipt.json
results/2026-12-21/pairs-v49/dev/s128/predictions.jsonl
results/2026-12-21/pairs-v49/dev/s128/run-receipt.json
results/2026-12-21/pairs-v49/dev/s256/predictions.jsonl
results/2026-12-21/pairs-v49/dev/s256/run-receipt.json
results/2026-12-21/pairs-v49/dev/s512/predictions.jsonl
results/2026-12-21/pairs-v49/dev/s512/run-receipt.json
results/2026-12-21/pairs-v49/scores/checkpoints.json
results/2026-12-21/pairs-v49/scores/checkpoints.jsonl
results/2026-12-21/pairs-v49/scores/dev.json
results/2026-12-21/pairs-v49/train/s064/train-receipt.json
results/2026-12-21/pairs-v49/train/s128/train-receipt.json
results/2026-12-21/pairs-v49/train/s256/train-receipt.json
results/2026-12-21/pairs-v49/train/s512/train-receipt.json
results/2026-12-21/project-v45/dev/s032/predictions.jsonl
results/2026-12-21/project-v45/dev/s032/run-receipt.json
results/2026-12-21/project-v45/dev/s064/predictions.jsonl
results/2026-12-21/project-v45/dev/s064/run-receipt.json
results/2026-12-21/project-v45/scores/checkpoints.json
results/2026-12-21/project-v45/scores/checkpoints.jsonl
results/2026-12-21/project-v45/scores/dev.json
results/2026-12-21/project-v45/train/s032/train-receipt.json
results/2026-12-21/project-v45/train/s064/train-receipt.json
results/2026-12-21/recall-v51/data/audit.json
results/2026-12-21/recall-v51/data/manifest.jsonl
results/2026-12-21/recall-v51/dev/recall/predictions.jsonl
results/2026-12-21/recall-v51/dev/recall/run-receipt.json
results/2026-12-21/recall-v51/dev/s016/predictions.jsonl
results/2026-12-21/recall-v51/dev/s016/run-receipt.json
results/2026-12-21/recall-v51/dev/s032/predictions.jsonl
results/2026-12-21/recall-v51/dev/s032/run-receipt.json
results/2026-12-21/recall-v51/dev/s064/predictions.jsonl
results/2026-12-21/recall-v51/dev/s064/run-receipt.json
results/2026-12-21/recall-v51/dev/s128/predictions.jsonl
results/2026-12-21/recall-v51/dev/s128/run-receipt.json
results/2026-12-21/recall-v51/scores/checkpoints.json
results/2026-12-21/recall-v51/scores/checkpoints.jsonl
results/2026-12-21/recall-v51/scores/dev.json
results/2026-12-21/recall-v51/scores/dev.jsonl
results/2026-12-21/recall-v51/scores/transfer.json
results/2026-12-21/recall-v51/scores/transfer.jsonl
results/2026-12-21/recall-v51/scores/triad.json
results/2026-12-21/recall-v51/train/recall/train-receipt.json
results/2026-12-21/recall-v51/train/s016/train-receipt.json
results/2026-12-21/recall-v51/train/s032/train-receipt.json
results/2026-12-21/recall-v51/train/s064/train-receipt.json
results/2026-12-21/recall-v51/train/s128/train-receipt.json
results/2026-12-21/recall-v51/transfer/base/predictions.jsonl
results/2026-12-21/recall-v51/transfer/base/run-receipt.json
results/2026-12-21/recall-v51/transfer/data/audit.json
results/2026-12-21/recall-v51/transfer/data/combined.jsonl
results/2026-12-21/recall-v51/transfer/recall/predictions.jsonl
results/2026-12-21/recall-v51/transfer/recall/run-receipt.json
results/2026-12-21/scale-v46/data/audit.json
results/2026-12-21/scale-v46/data/manifest.jsonl
review_chart_gaps.py
run_baseline.py
run_development_v3.py
run_lr_study.py
run_point_dev.py
run_point_training.py
scale-plan-v46.json
score_adjacent_v41.py
score_anchor_v47.py
score_contrast_v48.py
score_dense_v44.py
score_dev.py
score_difference_v2.py
score_dual_v15.py
score_evidence_v42.py
score_follow_v4.py
score_gap_v43.py
score_independent.py
score_mask_v6.py
score_matched_gap.py
score_mid_v50.py
score_motion_v5.py
score_numeric_context.py
score_offgrid_difference.py
score_operand_v9.py
score_pairs_v49.py
score_point_dev.py
score_point_training.py
score_project_v45.py
score_prompt_v10.py
score_recall_v51.py
score_release_v5.py
score_response_v4.py
score_short_contrast.py
score_stop_v7.py
score_strength.py
score_transfer_v6.py
select_difference_v3.py
select_gap_study.py
select_lr_study.py
train_anchor_v4.py
train_follow_v4.py
train_lora.py
train_mask_v6.py
train_mixed_v11.py
train_motion_v5.py
train_numeric_context.py
train_ratio_v14.py
train_response_v4.py
train_ruler_v35.py
train_short_contrast.py
train_triad_v23.py
train_unit_shift.py
transfer_balance_v36.py
transfer_borrow_v33.py
transfer_contrast_v48.py
transfer_digit_v27.py
transfer_gap_v43.py
transfer_guard_v24.py
transfer_half_v32.py
transfer_layer_v21.py
transfer_layout_v19.py
transfer_margin_v30.py
transfer_mid_v50.py
transfer_pair_v20.py
transfer_paired_v34.py
transfer_recall_v51.py
transfer_ruler_v35.py
transfer_splice_v37.py
transfer_teacher_v29.py
transfer_triad_v23.py
transfer_vision_v40.py
vision_v48.py""".splitlines()


def history_lock():
    digest=sha256(encode({k:sha(P/k) for k in HISTORY_FILES})).hexdigest()
    check(digest==HISTORY_SHA, "v51 dependency or evidence changed")
    dev=load(V51/"scores/dev.json")
    initial=load(v51.V50/"train/mid/train-receipt.json")["artifact_sha256"]
    check(authorize(dev,"recall")==load(V51/"scores/transfer.json")["adapter"] and
          dev["checkpoint"]=="s016", "v51 freeze drift")
    verified=v51.score(V51,load(V51/"transfer/data/audit.json"),True)
    check(not verified["may_check_reload"] and
          verified["transfer_checks"]==dict(axis=True,labels=True,probes=False), "v51 veto missing")
    stop_after(V51,"transfer")
    return dev["adapters"]["parent"],initial


def stop_after(root,stage):
    for later in ("dev","transfer","reload","regression","independent"):
        if later==stage:
            stage=None
        elif stage is None:
            folder={"reload":"repeat"}.get(later,later)
            check(not (root/folder).exists() and not (root/"scores"/(later+".json")).exists(),
                  "evidence after veto")
    check(stage is None and not (root.parent/("fresh-"+root.name.split("-")[1])).exists(),"bad veto")


def add_panel(state,root):
    visible,series,images,labels,_,source=state
    path=root/"transfer/data"/MANIFEST
    rows=read(path)
    names={x for q in rows for x in q["labels"]}
    hashes={q["image_sha256"] for q in rows}
    series_new={tuple(q["values"]) for q in rows}
    pairs={tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    observed=cooccurrences(rows)
    check(sha(path)==load(path.parent/"audit.json")["manifest"] and
          len(rows)==len({q["case_id"] for q in rows})==192 and len(names)==80 and
          len(hashes)==32 and len(series_new)==16 and len(pairs)==48 and pairs<=observed and
          not images & hashes and not labels & names and not series & series_new and not pairs & visible,
          "incomplete or repeated earlier transfer panel")
    visible.update(observed)
    series.update(series_new)
    images.update(hashes)
    labels.update(names)
    source[root.name.split("-")[1]+"_transfer"]=sha(path)


def add_training(state,root,plan):
    visible,series,images,labels,_,source=state
    path=root/"data/manifest.jsonl"
    rows=read(path)
    check(sha(path)==plan["manifest"] and sha(path.parent/"audit.json")==plan["audit"]
          and all(r["split"]=="train" for r in rows),"training manifest drift")
    hashes={q["image_sha256"] for q in rows}
    sequences={tuple(q["values"]) for q in rows}
    observed=cooccurrences(rows)
    if root.name=="scale-v53":
        names={x for q in rows for x in q["labels"]}
        check(len(rows)==192 and len(hashes)==64 and len(sequences)==32 and
              not images & hashes and not series & sequences and not labels & names,
              "dense chart overlap")
        images.update(hashes)
        series.update(sequences)
        labels.update(names)
        visible.update(observed)
    else:
        check(hashes<=images and sequences<=series and observed<=visible, "unregistered training image")
    source[root.name.split("-")[1]]=sha(path)


def verify_stage(root,reference,initial,forbidden):
    dev=development(root,True)
    plan=load(plan_file(root))
    arm=root.name.split("-")[0]
    check(dev["plan"]==sha(plan_file(root)) and plan["candidate"]==arm and
          plan["parent"]==dev["adapters"]["parent"]==reference and plan["initial"]==initial and
          plan["arms"]==list(STOPS[root.name]) and plan["stops"]==STOPS[root.name], "unregistered trial")
    if dev["may_check_transfer"]:
        adapter=authorize(dev,arm)
        check(dev["checkpoint"] in STOPS[root.name] and
              adapter["adapter_model.safetensors"] not in forbidden,"reused or changed adapter")
    else:
        check(dev["candidate"] is None, "candidate despite veto")
        adapter=None
    for stop in STOPS[root.name]:
        record=load(root/"train"/stop/"train-receipt.json")
        forbidden.add(record["artifact_sha256"]["adapter_model.safetensors"])
    return plan,adapter


def prior_veto(folder,adapter):
    if not adapter:
        stage="dev"
    else:
        frozen=load(folder/"transfer/data/audit.json")
        check(frozen["sources"]["adapter"]==adapter and frozen["sources"]["development"]==sha(folder/"scores/dev.json")
              and frozen["sources"]["script"]==sha(Path(__file__)),"previous adapter changed")
        results=score(folder,frozen,True)
        stage="transfer"
        if results["may_check_reload"]:
            again=reload_check(folder,results,True)
            stage="reload"
            if again["may_check_regression"]:
                verdict=regression(folder,again,True)
                check(not verdict["may_open_fresh"],"previous trial needs independent evaluation")
                stage="regression"
    stop_after(folder,stage)
    return stage


def inventory(root):
    reference,initial=history_lock()
    forbidden={a["adapter_model.safetensors"] for a in load(v51.v48.V40/"scores/dev.json")["adapters"].values()}
    for folder,path in ((v51.v48.V43,P/"gap-plan-v43.json"),(v51.v48.V44,P/"dense-plan-v44.json"),
                        (v51.v48.V45,P/"project-plan-v45.json"),(v51.v48.V47,v51.v48.ANCHOR_PLAN),
                        (v51.V48,v51.v48.PLAN),(v51.V49,v51.v50.PAIRS_PLAN),
                        (v51.V50,v51.v50.PLAN),(V51,v51.PLAN)):
        for arm in load(path)["arms"]:
            forbidden.add(load(folder/"train"/arm/"train-receipt.json")["artifact_sha256"]["adapter_model.safetensors"])
    state=v51.inventory(V51)
    add_panel(state,V51)
    proofs={}
    for key in ORDER[:ORDER.index(root.name)]:
        folder=DAY/key
        plan,adapter=verify_stage(folder,reference,initial,forbidden)
        add_training(state,folder,plan)
        stage=prior_veto(folder,adapter)
        if adapter:
            add_panel(state,folder)
        proofs[key]=dict(stage=stage,digest=sha(folder/"scores"/(stage+".json")))
    plan,adapter=verify_stage(root,reference,initial,forbidden)
    check(adapter is not None,"development declined all candidates")
    add_training(state,root,plan)
    visible,series,images,names,history,source=state
    new={n for group in sources(root).values() for n in group["labels"]}
    check(len(new)==80 and not names & new, "repeated category name")
    metadata=dict(candidate=plan["candidate"],adapter=adapter,plan=sha(plan_file(root)),
                  development=sha(root/"scores/dev.json"),script=sha(Path(__file__)),
                  inventory=history["sources_sha256"],manifests=source,prior_vetoes=proofs,
                  historical_lock=HISTORY_SHA,scorer=sha(P/"score_sprint_v52.py"),
                  visible_digest=sha256(encode(sorted(visible))).hexdigest())
    return visible,series,images,metadata


def canvas(intervals):
    check(intervals in INTERVALS,"unknown grid")
    return SIZE[0],SIZE[1]+14*max(intervals-27,0)


def plot(intervals):
    bottom=canvas(intervals)[1]-38
    return 96,bottom-14*intervals,704,bottom


def y_at(value,top,intervals):
    _,first,_,bottom = plot(intervals)
    return bottom-round(value*((bottom-first)/top))


@lru_cache(maxsize=6)
def unique(step,intervals):
    check(step in (10,20), "unknown step")
    top = step*intervals
    ys = {v:y_at(v,top,intervals) for v in range(1,top)}
    counts = Counter(ys.values())
    return frozenset(v for v,y in ys.items() if counts[y]==1)


def complete(ref, intervals, triple, seen):
    """Same v24 distractor ordering, excluding positions with nonunique inverse heights."""
    indices = SCENES[ref["scene"]-1][1]
    outside = [i for i in rank_order(ref) if i not in indices]
    check([ref["values"][i] for i in indices] == list(ref["triplet"]), "target positions")
    top = intervals*ref["tick_step"]
    eligible = unique(ref["tick_step"],intervals)
    rng = Random(SEED+ref["scene"])
    domains = []
    for i in outside:
        old = ref["values"][i]
        domain = range(2,triple[2]-2) if old<ref["triplet"][2] else range(triple[0]+3,top-1)
        pool = [v for v in domain if v!=old]
        rng.shuffle(pool)
        domains.append([v for v in pool if v in eligible])
    for a,b in product(*domains):
        if b-a<3:
            continue
        values = [0]*5
        for i,v in zip([*indices,*outside],(*triple,a,b),strict=True):
            values[i] = v
        if tuple(values) not in seen:
            return values
    return None


def choose(refs, intervals, pools, seen, taken=frozenset()):
    if not refs:
        return {}
    first,*rest = refs
    k = first["scene"]
    for _,triple,pairs in pools[k]:
        if taken & pairs:
            continue
        values = complete(first,intervals,triple,seen)
        if values is None:
            continue
        solution = choose(rest,intervals,pools,seen|{tuple(values)},taken|pairs)
        if solution is not None:
            return {k:values,**solution}
    return None


def tick_audit(step,intervals):
    check(step in (10,20),"unknown tick step")
    ys = [y_at(i*step,step*intervals,intervals) for i in range(intervals+1)]
    boxes = [[84-10*len(str(i*step)),y-6,84,y+7] for i,y in enumerate(ys)]
    spacing = min(a-b for a,b in zip(ys,ys[1:]))
    clearance = min(a[1]-b[3] for a,b in zip(boxes,boxes[1:]))
    check(spacing==14 and clearance>0,"tick clearance")
    return dict(boxes=boxes,clearance=clearance,min_spacing=spacing)


def allocate(refs,blocked,seen):
    trials = []
    for n in range(10,24):
        entry = pool_audit(refs,n,blocked)
        check(entry["distinct_pairs"]<entry["required"], "old scale not ruled out")
        trials.append(dict(entry,assigned=False))
    for n in INTERVALS:
        pools = {}
        for ref in refs:
            domain = unique(ref["tick_step"],n)
            pools[ref["scene"]] = [option for option in options(ref,n,blocked,set())
                                   if set(option[1])<=domain]
        order = sorted(refs,key=lambda r:len(pools[r["scene"]]))
        entry = pool_audit(refs,n,blocked)
        assignment = choose(order,n,pools,seen)
        trials.append(dict(entry,legal_triples=[len(pool) for pool in pools.values()],assigned=assignment is not None))
        if assignment is not None:
            return n,assignment,trials
    raise ValueError("no legal transfer on the registered canvas")


def sources(root):
    version=root.name.split("-")[1]
    labels_by_group=[" ".join(word+suffix for word in PREFIXES[root.name].split()) for suffix in SUFFIXES]
    original = load(TEMPLATES.parent/"audit.json")["geometry"]["metrics"]
    groups = {}
    for ref,text in zip(read(TEMPLATES)[::12],labels_by_group,strict=True):
        labels = text.split()
        check(len(labels)==5 and all(1<=len(s)<=3 for s in labels),"new label coverage")
        # Use a conservative glyph box. The pinned renderer verifies actual ink against it.
        groups[f"{version}-{ref['scene']:02d}"] = dict(original[ref["source_group"]],labels=labels,
                title=TITLES[ref["scene"]-1],title_boxes={"lm":[-1,-20,355,20],"mm":[-180,-20,180,20]},
                label_boxes=[[-35,-13,35,14] for _ in labels])
    return groups


def substitute(ref, values, n, groups, version):
    step = ref["tick_step"]
    scene = ref["scene"]
    source = f"{version}-{scene:02d}"
    labels = groups[source]["labels"]
    ranks = SCENES[scene-1][1]
    triplet = [values[k] for k in ranks]
    q = dict(ref, values=values, triplet=triplet, top_tick=n*step, source_group=source, labels=labels,
             title=groups[source]["title"])
    q.pop("image_sha256")
    check(rank_order(q)==rank_order(ref) and len(set(values))==5 and n in INTERVALS
          and all(a!=b for a,b in zip(values,ref["values"],strict=True))
          and set(values)<=unique(step,n) and all(x%step for x in triplet), "changed rank, axis or point")
    for field in ("case_id","image_id","pair_id","image_path"):
        q[field] = ref[field].replace("triangle-v40-", f"triangle-{version}-")
        check(q[field]!=ref[field], "wrong template id")
    if q["task"]=="difference":
        hi,lo = q["operands"] = [values[k] for k in q["indices"]]
        names = q["operand_labels"] = [labels[k] for k in q["indices"]]
        q["expected"] = hi-lo
        check(hi>lo and relation(hi-lo,step)==relation(ref["expected"],step), "gap stratum changed")
        previous = ref["operand_labels"]
    else:
        check(q["task"]=="read" and q["role"] in ("h","m","l"),"unexpected read")
        k = ranks["hml".index(q["role"])]
        q["read_label"],q["expected"] = labels[k],values[k]
        names, previous = [labels[k]], [ref["read_label"]]
    for old,new in zip(previous,names,strict=True):
        check(q["question"].count("「"+old+"」")==1,"template name mismatch")
        q["question"] = q["question"].replace("「"+old+"」","「"+new+"」")
    return q


def design(root,blocked,seen):
    templates = read(TEMPLATES)
    n,series,attempts = allocate(templates[::12],blocked,seen)
    groups = sources(root)
    rows = [substitute(r,series[r["scene"]],n,groups,root.name.split("-")[1]) for r in templates]
    check(len(rows)==len({q["case_id"] for q in rows})==192 and len({q["image_path"] for q in rows})==32,
          "question coverage")
    check(Counter((q["task"],q["value_labels"]) for q in rows)==
          {(task,flag):48 for task in ("difference","read") for flag in (False,True)},"strata")
    sequences = {tuple(q["values"]) for q in rows}
    check(len(sequences)==16 and not sequences & seen,"series overlap")
    pairs = {tuple(q["operands"]) for q in rows if q["task"]=="difference"}
    check(sum(q["task"]=="difference" and q["expected"]<q["tick_step"] for q in rows)==76, "short-gap count")
    check(len(pairs)==48 and not pairs & blocked, "historical target overlap")
    changes = [dict(scene=q["scene"],role=q["role"],before=r["expected"],after=q["expected"])
               for q,r in zip(rows,templates,strict=True) if q["task"]=="difference"
               and not q["value_labels"] and q["expected"]!=r["expected"]]
    visible = cooccurrences(rows)
    return rows,dict(seed=SEED,intervals=n,attempts=attempts,changed_gaps=changes,changed_ranks=[],
                     new_category_names=80,blocked_pairs=len(blocked),new_series=len(sequences),new_pairs=len(pairs),
                     unique_inverse_points=80,visible_pairs=len(visible),incidental_overlap=len(visible & blocked),
                     known_target_overlap=0,overlap_scope="All prior co-occurrences disallowed as targets. "
                     "Incidental overlap counts visible pairs including distractors.")


def header(step,intervals):
    if intervals<=25:
        top=plot(intervals)[1]
        return 96 if step==20 else 376,max(21,top-75),top-32
    return 219 if step==20 else 400,21,24


def geometry(rows,groups):
    n = rows[0]["top_tick"]//rows[0]["tick_step"]
    bounds = plot(n)
    bottom = bounds[3]
    ticks = {str(s):tick_audit(s,n) for s in (10,20)}
    charts,shifted = {},[]
    for a,b in zip(rows[::12],rows[6::12],strict=True):
        fixed = ("scene","color","tick_step","top_tick","chart_type","source_group","unit","values")
        check(a["value_labels"] is False and b["value_labels"] is True and all(a[k]==b[k] for k in fixed),
              "different paired views")
        step,top = a["tick_step"],a["top_tick"]
        src = groups[a["source_group"]]
        check(top==n*step and src["kind"]==a["chart_type"] and src["unit"]==a["unit"] and
              [src["labels"][i] for i in a["indices"]]==a["operand_labels"],"source mismatch")
        check(set(a["values"])<=unique(step,n), "nonunique integer position")
        points = [[x,y_at(v,top,n)] for x,v in zip(XS,a["values"],strict=True)]
        annotations = []
        for (x,y),v in zip(points,a["values"],strict=True):
            half = 5*len(str(v))+2
            annotations.append([x-half,y-23,x+half,y-6])
        title_x,title_y,unit_y=header(step,n)
        unit = place_unit(translated(src["unit_box"],96,unit_y),annotations)
        if unit["dy"]:
            shifted.append(a["scene"])
        title = translated(src["title_boxes"]["lm" if step==20 else "mm"],title_x,title_y)
        labels = [translated(box,x,bottom+23) for box,x in zip(src["label_boxes"],XS,strict=True)]
        axes = [title,unit["final"],*labels,*ticks[str(step)]["boxes"]]
        text = axes+annotations
        check(all(0<=x<r<=canvas(n)[0] and 0<=y<d<=canvas(n)[1] for x,y,r,d in text),"text outside canvas")
        margin = min(gap(box,[95,bounds[1]-7,706,bottom+8]) for box in axes)
        clear = min(gap(x,y) for x,y in combinations(text,2))
        check(margin>0 and clear>0,"axis, title or data overlap")
        charts[str(a["scene"])] = dict(points=points,unit=unit,title=title,labels=labels,annotations=annotations,
                                     min_text_gap=clear,min_axis_data_gap=margin)
    return dict(canvas=list(canvas(n)),before=list(v51.plot(25)),plot=list(bounds),metrics=groups,
                shifted_scenes=shifted,charts=charts),ticks


def render_panel(folder,rows,font,geometry):
    """Same source, colours, grid and fonts as v35, with the registered interval count."""
    import PIL
    from PIL import Image,ImageDraw
    from build_release_data import get_font,TEXT
    from build_difference_v3 import GEOMETRY
    size,_,bg,palette = GEOMETRY["train"]
    left,top,right,bottom = geometry["plot"]
    intervals = (bottom-top)//14
    face = {s:get_font(font,s) for s in (17,20,21,32)}
    (folder/"images").mkdir(parents=True,exist_ok=False)
    for q in rows[::6]:
        record = geometry["charts"][str(q["scene"])]
        src = geometry["metrics"][q["source_group"]]
        color,s = q["color"],q["tick_step"]
        check(color in palette and size==SIZE,"image drift")
        image = Image.new("RGB",canvas(intervals),bg)
        draw = ImageDraw.Draw(image)
        title_x,title_y,unit_y=header(s,intervals)
        draw.text((title_x,title_y),src["title"],font=face[32],fill=TEXT,anchor="lm" if s==20 else "mm")
        draw.text((left,unit_y+record["unit"]["dy"]),"单位："+src["unit"],font=face[20],fill=TEXT,anchor="lm")
        for tick in range(0,q["top_tick"]+1,s):
            y = y_at(tick,q["top_tick"],intervals)
            draw.line((left,y,right,y),fill="#C3CCD1",width=1)
            draw.text((left-12,y),str(tick),font=face[17],fill=TEXT,anchor="rm")
        draw.line((left,top,left,bottom,right,bottom),fill="#60717E",width=2)
        for x,label in zip(XS,src["labels"],strict=True):
            draw.text((x,bottom+23),label,font=face[21],fill=TEXT,anchor="mm")
        points = list(map(tuple,record["points"]))
        if q["chart_type"]=="bar":
            for x,y in points:
                draw.rectangle((x-32,y,x+32,bottom-1),fill=color)
        else:
            draw.line(points,fill=color,width=5)
            for x,y in points:
                draw.ellipse((x-7,y-7,x+7,y+7),fill=color,outline=bg,width=1)
        if q["value_labels"]:
            for (x,y),v in zip(points,q["values"],strict=True):
                draw.text((x,y-15),str(v),font=face[17],fill=TEXT,stroke_width=2,stroke_fill=bg,anchor="mm")
        image.save(folder/q["image_path"],format="PNG")
    return {"font":sha(font),"pillow":PIL.__version__}


def panel(root,font=None):
    blocked,seen,old_images,metadata = inventory(root)
    rows,extra = design(root,blocked,seen)
    folder = root/"transfer/data"
    expected = load(TEMPLATES.parent/"audit.json")["environment"]
    groups = sources(root)
    extra["geometry"],extra["ticks"] = geometry(rows,groups)
    if font is not None:
        import PIL
        check(not folder.parent.exists(),"transfer already opened")
        check(expected=={"font":sha(font),"pillow":PIL.__version__},"render settings changed")
        verify_font(font,groups)
        rebuild = root/"transfer/rebuild"
        for dest in (folder,rebuild):
            check(render_panel(dest,rows,font,extra["geometry"])==expected,"render settings drift")
        images = {q["image_path"]:sha(folder/q["image_path"]) for q in rows[::6]}
        check(all(sha(rebuild/k)==v for k,v in images.items()),"render mismatch")
    else:
        images = {q["image_path"]:q["image_sha256"] for q in read(folder/MANIFEST)}
        if (folder/"images").exists():
            check(all(sha(folder/k)==v for k,v in images.items()),"image drift")
    check(len(images)==len(set(images.values()))==32 and not set(images.values()) & old_images
          and all(re.fullmatch("[0-9a-f]{64}",h) for h in images.values()), "image coverage")
    manifest = lines([dict(q,image_sha256=images[q["image_path"]]) for q in rows])
    result = dict(scope=f"Transfer veto for {root.name}. No selection or release.",
                  environment=expected,sources=metadata,manifest=sha256(manifest).hexdigest(),**extra)
    archive(folder,{MANIFEST:manifest,"audit.json":encode(result)},font is None)
    return result


def score(root,frozen,replay):
    from audit_triad_v23 import summarize
    report = run_panel(root,frozen,replay,root.name.split("-")[0])
    folder = root/"scores"
    archive(folder,{"triad.json":encode(summarize(read(folder/"transfer.jsonl")))},replay)
    return report


if __name__=="__main__":
    cli = argparse.ArgumentParser(allow_abbrev=False)
    cli.add_argument("--root",required=True,type=Path)
    group = cli.add_mutually_exclusive_group()
    group.add_argument("--font",type=Path)
    group.add_argument("--score",action="store_true")
    group.add_argument("--reload",action="store_true")
    group.add_argument("--regression",action="store_true")
    cli.add_argument("--replay",action="store_true")
    args = cli.parse_args()
    if args.font and args.replay:
        cli.error("cannot render in replay mode")
    frozen = panel(args.root,args.font)
    print("Transfer manifest",frozen["manifest"])
    if args.score or args.reload or args.regression or args.replay:
        transfer = score(args.root,frozen,args.replay or not args.score)
        if args.reload or args.regression:
            reload = reload_check(args.root,transfer,args.replay or args.regression)
            if args.regression:
                regression(args.root,reload,args.replay)
