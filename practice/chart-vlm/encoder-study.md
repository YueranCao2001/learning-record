# 单位移实验的视觉定位与输入尺寸复核

本次使用冻结的 `Qwen/Qwen3-VL-2B-Instruct`，版本 `89644892e4d85e24eaac8bacfd4f463576704203`。实验只读取训练和开发图。两份方案均在对应运行前固定。[当天记录](../../daily/2026/12/2026-12-15-chart-vlm-tick-spacing.md#14-哪个点动了) · [定位方案](https://github.com/YueranCao2001/learning-record/commit/3dda986a03d19f9a59f1b8e32c6f261e9b91f97c) · [输入方案](https://github.com/YueranCao2001/learning-record/commit/09000ed4f03602d06c699fa717d16325e6766d29)

## 复核顺序

在仓库根目录运行。只重算已保存的定位、回答和配对统计时使用 Python 标准库即可，无需模型、图片或网络。原始特征矩阵不入库。若要从图像和权重验证数值，需执行下方的 GPU 流程。

```powershell
$project = 'practice/chart-vlm'
$day = "$project/results/2026-12-15"
python -B -m unittest discover -s $project -p 'test_encoder_shift.py'
if ($LASTEXITCODE -ne 0) { throw 'Spatial checks failed' }
python -B "$project/score_encoder_shift.py" --root "$day/encoder" --replay
if ($LASTEXITCODE -ne 0) { throw 'Localization replay failed' }
python -B "$project/score_scale_shift.py" --root "$day/scale" --replay
if ($LASTEXITCODE -ne 0) { throw 'Scale replay failed' }
```

| 需要回答的问题 | 核对方法 |
| --- | --- |
| 训练图如何确定定位方式 | [32 对训练图的特征统计](results/2026-12-15/encoder/run/train.jsonl)。只比较原始与单位长度向量的欧氏距离，使用训练图命中数较高的一种，相同则选原始距离 |
| 特征比较如何重算 | [开发图逐对记录](results/2026-12-15/encoder/run/micro.jsonl)与[定位汇总](results/2026-12-15/encoder/summary.json)。图像输入经过视觉模型，取 `get_image_features` 返回的最终合并结果及索引 5、11、17 的三组中间输出。不同输出分别比较，避免跨层比较向量的数值大小 |
| 生成与定位是否一致 | [尺寸对照汇总](results/2026-12-15/scale/scores/summary.json)、[三组差值](results/2026-12-15/scale/scores/main.jsonl)、[三组单点](results/2026-12-15/scale/scores/probes.jsonl)。配对记录中的 `located` 依次对应 5、11、17 和最终输出 |
| 再跑一次是否复现 | 每组视觉实验各启动两次进程，第二次反向读取图像。核对每幅图的四路特征指纹、逐对统计文件指纹。Git 中只保留一份相同明细和两份回执。自由生成的两种放大条件各执行一次，原图复用上轮基座输出 |

## 坐标与统计口径

- 合并前的四个连续输入块对应一个二维位置。以图像处理器输出的行列各除以 2 得到合并网格。原开发图为 16 行 25 列，训练图为 16 行 24 列。坐标从 0 开始，按行、列排列。
- 根据第一张图的柱顶或折线点坐标，以像素中心投影到合并网格。主指标先在所有位置求特征距离峰值，再检查它是否在移动点中心或相邻一格内。五个预先给定的 3 × 3 窗口互不重叠。受限比较要求移动点窗口的最大值严格超过其他四个窗口。背景单独使用两图中输入与左上角纯背景块完全一致的位置，窗口以外并非都是背景。
- 方向判断额外使用移动点的已知位置。对训练图，计算窗口内第二张减第一张的平均特征向量，单位化后乘以数值变化符号。对 32 对训练图求平均并单位化，得到“数值升高”的参照方向。开发时按点积正负判断升降，零分算错。单个问题能否直接读出数值仍按原回答检查。
- [固定裁图](build_scale_shift.py)统一取左闭右开矩形 `(48, 76, 784, 492)`，缩放到 1600 × 904，上下各填充 60 像素原背景。脚本逐图检查被移除的非背景像素仅位于顶部标题区。整图版本直接缩放至 1600 × 1024。二者的合并网格均为 32 行 50 列。比较定位时先将高分辨率峰值中心映回原画布，再落到原 16 × 25 网格。填充区命中一律算错。
- 每对明细有三列，依次为指定点、另一点、直接差值。[整图放大](results/2026-12-15/scale/scores/full-pairs.jsonl)和[固定裁图](results/2026-12-15/scale/scores/crop-pairs.jsonl)与[原图](results/2026-12-15/scale/scores/original-pairs.jsonl)题号一致。无效读数不补零。各对可能共用锚点，统计只描述当前图组。

## 重建与实跑

沿用[单点移动实验](README.md#12-月-15-日单点移动一个单位)的 `$study/data`、`$renderPython`、`$modelPython`、`$snapshot` 和离线模型环境。令 `$fresh` 指向新的工作目录，避免混用不同运行结果。图像生成环境使用 Pillow 13.0.0，推理环境用 Pillow 11.3.0、Transformers 4.57.1 和 PyTorch 2.7.1+cu128。

```powershell
$enc = "$fresh/encoder"
$scale = "$fresh/scale"
& $renderPython -B "$project/build_scale_shift.py" --data "$study/data/micro" --output "$scale/data"
if ($LASTEXITCODE -ne 0) { throw 'Resizing failed' }
if ((Get-FileHash "$scale/data/scale.json").Hash -ne (Get-FileHash "$day/scale/scale.json").Hash) { throw 'Scale inputs changed' }
$previousPath = $env:PYTHONPATH
try {
    if ($visionDeps) { $env:PYTHONPATH = $visionDeps }
    $argsEnc = @('--data', "$study/data", '--model-snapshot', $snapshot)
    & $modelPython -B "$project/run_encoder_shift.py" @argsEnc --output "$enc/run"
    if ($LASTEXITCODE -ne 0) { throw 'Encoder extraction failed' }
    & $modelPython -B "$project/run_encoder_shift.py" @argsEnc --output "$enc/recheck" --reverse
    if ($LASTEXITCODE -ne 0) { throw 'Encoder repeat failed' }
    & $modelPython -B "$project/score_encoder_shift.py" --root $enc
    if ($LASTEXITCODE -ne 0) { throw 'Encoder scoring failed' }
    foreach ($mode in @('full','crop')) {
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$scale/data/$mode/combined.jsonl" --output "$scale/$mode"
        if ($LASTEXITCODE -ne 0) { throw "Generation failed for $mode" }
    }
    $argsPeak = @('--data', "$scale/data", '--model-snapshot', $snapshot)
    & $modelPython -B "$project/measure_scale_peaks.py" @argsPeak --output "$scale/peaks"
    if ($LASTEXITCODE -ne 0) { throw 'Scale peaks failed' }
    & $modelPython -B "$project/measure_scale_peaks.py" @argsPeak --output "$scale/recheck" --reverse
    if ($LASTEXITCODE -ne 0) { throw 'Scale repeat failed' }
} finally {
    $env:PYTHONPATH = $previousPath
}
python -B "$project/score_scale_shift.py" --root $scale
if ($LASTEXITCODE -ne 0) { throw 'Scale scoring failed' }
```

尺寸对照使用仓库中冻结的原图基座输出和原图特征峰值作为参照。改变处理器、模型精度或图像位置后不应与本次归档混用。
