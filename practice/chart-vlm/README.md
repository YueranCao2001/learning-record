# 中文图表理解与视觉语言模型微调

用本地图像模型读取合成中文柱状图和折线图，检验 LoRA 是否改善读数和比较，并检查同题换数据、同数据换配色时的回答。图表由确定性脚本生成，程序保存原始数值和题目预期答案。

## 12 月 8 日开放开发基线

RTX 5070 上完成两轮 16 题推理，逐题输出一致，严格通过 1/16。原始输出有 15 条 Markdown 围栏，单独做格式诊断后仍有差值和类别错误。[日期笔记](../../daily/2026/12/2026-12-08-chart-vlm-baseline.md) · [评分摘要](results/2026-12-08/open-baseline/summary.json) · [复跑记录](results/2026-12-08/open-baseline/replay-verification.json)

开放集共 16 题，八张柱状图、八张折线图，每题输入一张图和一个问题。4 组配对保留题目、坐标轴和配色，仅变更图中的数值。另 4 组保留数据、文字和布局，仅换绘制颜色。图上没有为每个数据点另印数值。生成清单保存答案与单位，推理脚本只把图像和问题放进提示。

- 单题要求输出含 `answer`、`unit` 的 JSON 对象。数值用整数，类别用图中的原文，单位单独填写。逐项记录格式、类型、单位和答案错误。
- 配对分别报告两题都答对，以及答案是否按预期改变或保持。关系符合只说明两个解析出的答案之间满足该条件。单位错误或两边都错仍可能符合关系。
- 本组用于定位错误，独立测试按图表模板隔离后另行冻结。

## 本地复现

以下命令从仓库根目录运行。`$renderPython` 使用有 Pillow 13.0.0 的 Python 3.12 环境和同一版微软雅黑字体 `msyh.ttc`。`$modelPython` 使用具备 CUDA BF16 的 PyTorch，本次环境为 PyTorch `2.7.1+cu128`、torchvision `0.22.1+cu128`、Transformers `4.57.1`、Pillow `11.3.0`。若视觉依赖以独立 `--target` 目录安装，请在当前终端将该目录加入 `PYTHONPATH`。

先将 [Qwen3-VL-2B-Instruct 固定版本](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct/tree/89644892e4d85e24eaac8bacfd4f463576704203) 下载到本地，并把 `$snapshot` 指向名为 `89644892e4d85e24eaac8bacfd4f463576704203` 的快照目录。模型从该目录离线加载。`$runRoot` 选择新的输出目录，推理入口会拒绝覆盖已有运行。

```powershell
$project = 'practice/chart-vlm'
$inputDir = Join-Path $runRoot 'inputs'
$runDir = Join-Path $runRoot 'baseline'
$font = Join-Path $env:WINDIR 'Fonts\msyh.ttc'
& $renderPython "$project/build_dev.py" --output $inputDir --font $font
if ($LASTEXITCODE -ne 0) { throw 'Chart rendering failed' }
& $modelPython "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$inputDir/manifest.jsonl" --output $runDir
if ($LASTEXITCODE -ne 0) { throw 'Model inference failed' }
& $modelPython "$project/score_dev.py" --manifest "$inputDir/manifest.jsonl" --predictions "$runDir/predictions.jsonl" --output "$runDir/scores.jsonl" --summary "$runDir/summary.json"
if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
```

渲染环境的 Pillow 版本和字体文件影响 PNG 指纹。启动推理前检查权重和逐张图像的 SHA-256。运行记录包含软件版本、生成参数、模型加载时间及 CUDA 峰值。单题生成计时从输入在 GPU 上就绪后开始，到生成完成并同步 CUDA 为止。

## 本周计划

| 日期 | 验收目标 |
| --- | --- |
| 12 月 8 日 | 跑通 16 道开发题基线，归档逐题预测、评分和显存 |
| 12 月 9 日 | 准备训练样本，冻结 48 道独立测试题及发布门槛 |
| 12 月 10 日 | 验证单步、完成一轮固定预算 LoRA、保存并重载 |
| 12 月 11 日 | 运行配对验收、同步 GitHub 结项报告，达标模型再发布 Hugging Face 并回读 |
