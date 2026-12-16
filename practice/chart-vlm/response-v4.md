# 图表 LoRA v4 修复与独立验收

**开发 7/7，独立验收原要求 9/9、新增要求 6/7，保留本地权重。** 新独立集上 48 条回答都符合 JSON 约定，最大项 16/16，严格答对 41/48。唯一未通过的条件是全部直接差值必须比基座多答对至少一道。两者均为 11/16。项目继续，未上传这份权重。

[12 月 16 日笔记](../../daily/2026/12/2026-12-16-chart-vlm-development-gates.md#8-如何修复输出格式和最大项) · [独立验收](#新独立验收) · [正式判定](results/2026-12-16/response-v4/independent/decision.json) · [复算](#只复算已有回答)

[首轮失败](independent-v3.md) · [训练数据与回答格式](#为什么要把数字训练和输出格式分开检查) · [单点复习](#一次读数复习后的开发判定) · [相邻点实验](#追加诊断模型的回答是否跟随相邻点)

文中 v3 表示已看过的开发与回归题，v4 表示另行冻结的新评测。两批题的绝对分数不作直接比较。

## 新独立验收

**原要求 9/9，新增要求 6/7。** 评测开始前已[冻结候选](https://github.com/YueranCao2001/learning-record/commit/e641522b2c158a3e6a6e0296713e6f947029d23b)并通过[预检](results/2026-12-16/response-v4/independent/before.json)。基座、候选、独立进程重载各生成 80 条。原始回答、词元数和图像网格重载一致 80/80。下表依照[原发布协议](release-protocol-v1.json)和[差值协议](difference-protocol-v2.json)分别判定，所有条件都满足才进入 Hub 核验。

| 原始输出及视觉答值 | 候选实测 | 最低要求 |
| --- | ---: | ---: |
| JSON 结构合格 | 48/48 | 46/48 |
| 严格正确 | 41/48 | 32/48 |
| 严格正确增量 | +41 | +8 |
| 视觉答值正确 | 41/48 | 34/48 |
| 视觉答值增量 | +2 | −2 |
| 无标注图视觉答值增量 | +3 | −2 |
| 两张都严格正确的图对 | 19/24 | 12/24 |
| 换数值的图对 | 8/12 | 5/12 |
| 换配色的图对 | 11/12 | 5/12 |

新独立集上基座 48 条主回答都带 Markdown 围栏，原始严格正确为零。+41 主要反映严格格式要求。按相同规则格式化后，基座答对 38/48，候选 41/48，共改对 5 道、改错 2 道。最大项从 15/16 提升到 16/16。不能将原始增量解释为多看懂了 41 张图。

| 格式化后 | 基座 | 候选 | 最低增量 | 判定 |
| --- | ---: | ---: | ---: | --- |
| 无标注图直接差值 | 3/8 | 4/8 | +1 | 通过 |
| 全部直接差值 | 11/16 | 11/16 | +1 | **未通过** |
| 单点严格正确 | 12/16 | 14/16 | 0 | 通过 |
| 单点数值正确 | 12/16 | 14/16 | 0 | 通过 |
| 数值主问题单位 | 32/32 | 32/32 | 0 | 通过 |
| 探针数值 | 25/32 | 27/32 | 0 | 通过 |
| 探针单位 | 32/32 | 32/32 | 0 | 通过 |

**为什么总体差值没有增长？** 无标注图改对 `01-b` 和 `07-b`、改错 `01-a`，净增 1 道。有标注图的 `06-b` 问九批比六批多多少件，基座经格式化后正确。候选单独问两点时返回 26 和 16，直接问差值却回答 43 件。这道题使有标注图从 8/8 降至 7/8，抵消了无标注图的增益。探针读对不能当作直接答对。

| 差值与刻度间距的关系 | 无标注图，基座 → 候选 | 有标注图，基座 → 候选 |
| --- | ---: | ---: |
| 小于一格 | 0 → 0 / 3 | 3 → 3 / 3 |
| 等于一格 | 2 → 1 / 2 | 2 → 1 / 2 |
| 大于一格 | 1 → 3 / 3 | 3 → 3 / 3 |

无标注图的改善来自大于一格的差值。小于一格的三题仍为 0/3，其中两题是同一数列的配色变化，不能外推到所有短差值。剩余两道单点错误为 132 读成 130、51 读成 50。

**复核提示在新题上也有漏报。** 冻结候选的 16 道差值题中，工具提示 6 道，发现 5 道错误中的 4 道。误报 `01-b` 和 `07-b`。漏掉的 `03-b` 直接回答 4，探针给出 32 和 28，二者相减也是 4。真实数值为 32 和 29，正确差值是 3。即使两个回答一致，仍有必要保留原始评分。

[正式判定](results/2026-12-16/response-v4/independent/decision.json) · [逐题记录](results/2026-12-16/response-v4/independent/paired.jsonl) · [两点读数](results/2026-12-16/response-v4/independent/gaps.jsonl) · [复核提示](results/2026-12-16/response-v4/independent/review.jsonl)

## 追加诊断，模型的回答是否跟随相邻点

`06-b` 的 43 恰好等于十批的 59 减六批的 16。这给出一个可以检验的猜想，模型可能在直接作答时使用了相邻点。为避免重复测量同一张考题，保持权重冻结，另用训练侧的 6 个来源、两种刻度，构造 12 组有数值标注的图。每组 4 张，始终问第 4 个点比第 1 个点多多少。第 4 个点和第 5 个点分别有两个高度，相差一格。每次只改其中一个高度，另一个点有高低两种状态，所以每组产生两次目标对照和两次相邻点对照。对照之间共用图片。

| 图型 | 直接答对 | 目标升高一格，答案恰好增加一格 | 只升高相邻点时答案发生变化 |
| --- | ---: | ---: | ---: |
| 柱图 | 10/24 | 0/12 | 0/12 |
| 折线图 | 13/24 | 4/12 | 2/12 |
| 合计 | 23/48 | 4/24 | 2/24 |

两次相邻点造成的变化分别是 +22 和 +3，均不等于当时的刻度 10。没有观察到回答稳定跟随相邻点。更突出的问题是对目标点数值变化反应不可靠。以 `bar-2-10` 为例，直接差值应从 10 变为 20，模型却四次都答 20。换一种问法、改动其他图表元素或使用未见来源时是否相同，仍需另外检验。此项在发布决定之后进行，不改变分数。

[配对程序](check_neighbour_v4.py) · [控制变量和输入](results/2026-12-16/response-v4/neighbour/manifest.jsonl) · [逐组输出变化](results/2026-12-16/response-v4/neighbour/audit.json)

复现这项诊断时用新的输出目录作为 `$neighbour`，模型和渲染环境沿用文末说明。

```powershell
$oldPath = $env:PYTHONPATH
try {
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/check_neighbour_v4.py" --root $neighbour --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Diagnostic input failed' }
    $env:PYTHONPATH = $visionDeps
    & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$neighbour/manifest.jsonl" --adapter $adapter --output "$neighbour/model"
    if ($LASTEXITCODE -ne 0) { throw 'Generation failed' }
    python -B -S "$project/check_neighbour_v4.py" --root $neighbour
    if ($LASTEXITCODE -ne 0) { throw 'Diagnostic scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

## 为什么要把数字训练和输出格式分开检查

上轮 [`halves` 训练脚本](train_short_contrast.py)在带 Markdown 围栏的开头之后监督数字和逗号换行，开头本身不计损失，训练到逗号换行即结束。200 道题中 168 道差值、32 道读数，最大项为零。模型没有从这批标签学习如何直接生成左花括号、何时返回名称、如何结束回答。上轮基座也有 46/48 条主回答无法直接解析。训练缺口可以解释为什么缺少纠正信号，无法单凭这次对比把围栏行为全部归因于微调。

**数据中的捷径可以直接计算。** 从旧训练集的 144 道新增无标注差值中，只取题干前三字、颜色、刻度间距，按三者分组，在每组内始终猜最常出现的答案。旧生成器用同一个序号的余数决定差值、问法和配色，8 组各自只有一个答案。这个查表方法在原样本上能得到 144/144。它不需要查看图中点位。这能证明训练数据容许这种解法，无法证明模型实际采用了它。

[新生成器](build_balanced_v4.py)把柱图与折线图、两种刻度、两种配色、两种问法交叉，再各重复一次。32 个场景各生成 6 张图。每个场景固定低点、其余数据点、提问、配色与坐标轴，只移动高点。按一格的大小分别取半格减一、半格、一格减一、一格、两格、三格。低点有 16 个位于两刻度中点，另 16 个位于其他位置。

| 只看问法、配色和刻度 | 每组不同答案数 | 最多猜对 |
| --- | ---: | ---: |
| 原新增题 | 1 | 144/144 |
| 新数据的第一批场景 | 6 | 16/96 |
| 两批场景合计 | 6 | 32/192 |

表内只统计新增题的样本内多数答案。它既不使用模型，也不代表预测精度。[各组答案分布](results/2026-12-16/response-v4/scores/shortcut.json) · [数据审计](results/2026-12-16/response-v4/data/audit.json)

## 第一组实验，改动回答格式和训练数据

[方案](response-plan-v4.json) · [训练入口](train_response_v4.py) · [开发判定](results/2026-12-16/response-v4/scores/selection.json) · [逐题对比](results/2026-12-16/response-v4/scores/dev.jsonl)

使用同一个 Qwen3-VL-2B-Instruct 本地快照、秩 8、缩放参数 16、语言侧注意力投影、种子 608、单样本 AdamW，学习率固定为 `1.25e-5`。四组各从相同初始参数开始，遍历各自的训练集一次。所有组均在训练时屏蔽用户和系统输入，完整监督助手的 JSON 和结束符。自由生成沿用原推理脚本、系统提示与贪心设置，未插入强制开头。

前两组在同样的 96 道原题上比较排版，均包含 16 道最大项。多行版保留缩进和冒号后的空格，紧凑版省去空白。后两组保留多行版并增加配对场景。后两次实验同时增加样本和更新次数，不能只归因为训练分布变化。

| 开发组 | 步数 | 监督词元 | 原始结构 /24 | 原始严格 /24 | 无标注差值 /6 | 差值 /12 | 读数 /8 | 最大项 /4 | 开发门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 基座 | 0 | — | 4 | 4 | 4 | 10 | 6 | 4 | 参照 |
| 多行 `pretty` | 96 | 1,715 | 22 | 18 | 4 | 10 | 6 | 2 | 5/7 |
| 紧凑 `compact` | 96 | 1,059 | 22 | 9 | 0 | 2 | 5 | 2 | 2/7 |
| 16 个场景 `paired` | 192 | 3,411 | 22 | 20 | 4 | 10 | 8 | 2 | 5/7 |
| 32 个场景 `balanced` | 288 | 5,107 | 22 | 19 | 4 | 10 | 7 | 2 | 5/7 |

按题型的得分均为使用同一格式化器后的严格正确数。两种排版的原始结构均有 22 条合规，但差值相差 8 道。开发结果支持优先保留多行版，尚未把空格、缩进和换行逐项分离。增加场景时，单点从 6/8 到 8/8，再回落到 7/8。四组均未补齐两项直接差值增量。

## 第二组实验，区分裸名称和读图错误

[追加方案](follow-plan-v4.json) · [继续训练](train_follow_v4.py) · [筛选结果](results/2026-12-16/response-v4/follow/scores/selection.json) · [逐题对比](results/2026-12-16/response-v4/follow/scores/dev.jsonl)

检查 `paired` 的两道最大项错误，两次都生成了“亲子餐”三个字，缺少对象结构和空单位。原训练集的 16 道最大项只有一种问法。追加试验从同一份 `paired` 参数开始，复核可训练参数指纹，重新初始化优化器。每张最大项训练图各用两种新问法重复询问。联合训练另取 32 个场景，每个场景把半格减一练习两次、一格和两格各练习一次。题干和颜色在每个场景内保持不变，按相同顺序洗牌。

| 从 `paired` 继续 | 步数 | 学习率 | 结构 /24 | 原始严格 /24 | 无标注差值 /6 | 差值 /12 | 读数 /8 | 最大项 /4 | 开发门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 只补问法 `names` | 32 | 4e-6 | 24 | 21 | 4 | 10 | 7 | 4 | 5/7 |
| 加差值 `joint` | 160 | 4e-6 | 24 | 21 | 4 | 10 | 7 | 4 | 5/7 |
| 提高学习率 `strong` | 160 | 1.2e-5 | 24 | 19 | 3 | 9 | 6 | 4 | 5/7 |

`names` 的 `12-a/b` 现在都返回了含“亲子餐”和空单位的对象。`09-a` 却从正确的 41 回到 40，保住类别付出了一道读数的代价。`strong` 又把一道原本答对的 10 改成了 9。额外类别样本同时改变了问法和训练次数，不能把提升归于某个具体词。

## 已见题回归，修复是否覆盖旧故障

三组都没满足开发要求。按追加方案，原始严格正确数最高的两组并列时，取顺序在先的 `names` 做故障复测。独立进程重载 48 条开发原文、词元数与网格一致。随后用固定的 80 道旧评测输入与旧基座原文重新比较，其中 32 道为读数探针。下表后五行均用同一格式化器，前两行直接检查生成原文。

| v3 已见主问题 | 基座 | 旧候选 | 修复版 `names` |
| --- | ---: | ---: | ---: |
| 原始结构合格 | 2/48 | 0/48 | **48/48** |
| 原始严格正确 | 2/48 | 0/48 | **41/48** |
| 全部严格正确 | 37/48 | 32/48 | **41/48** |
| 有标注差值 | 6/8 | 8/8 | 8/8 |
| 无标注差值 | 3/8 | 0/8 | 3/8 |
| 单点读数 | 13/16 | 14/16 | 14/16 |
| 最大项 | 15/16 | 10/16 | **16/16** |

相对格式化后的基座，4 道改对、0 道改错。`04-a/b` 同一数列换色，答案从 47 改对为 49。`15-b` 从 38 改对为 37。`21-a` 保留名称“六点半”，同时纠正单位。4 道改善只涉及 3 对图。用原门槛回算得到 9/9 和 6/7，差的一项是无标注直接差值相对基座至少增加一道。

**剩余 7 道错题全是无标注图。** 两道单点把 101 和 51 各少读了 1。另五道直接差值里，`01-a` 与 `07-a/b` 的两个探针均读对，直接回答仍错。`05-a/b` 至少有一个探针读数错误。直接回答与探针是独立提问，无法据此推断模型在内部做了哪一步计算。另需留意 `03-a/b` 的两个探针同时多读 1，程序相减碰巧正确。

[回归统计](results/2026-12-16/response-v4/follow/scores/regression.json) · [原始与格式化逐题得失](results/2026-12-16/response-v4/follow/scores/regression.jsonl) · [操作数与差值](results/2026-12-16/response-v4/follow/scores/gaps.jsonl)

## 能否把两份权重的优势直接合在一起

保持 `names` 的更新量，分别加上旧 `alpha=14` 更新量的 50%、75%、100%。将两个秩 8 的低秩分解沿秩维拼接为秩 16，缩放参数 32。保留第一份的左右矩阵，对第二份的输出矩阵乘以对应比例和 14/16，推理时统一乘以 32/16。112 个投影各用固定向量检查，最大绝对差小于 `5e-10`。该检查验证矩阵运算，不能保证模型的生成行为也会线性叠加。

| 旧更新量比例 | 结构 /24 | 无标注差值 /6 | 差值 /12 | 读数 /8 | 最大项 /4 | 主问题 /24 | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 50% | 24 | 3 | 9 | 5 | 4 | 18 | 3/7 |
| 75% | 24 | 3 | 9 | 5 | 4 | 18 | 3/7 |
| 100% | 20 | 5 | 10 | 5 | 0 | 15 | 3/7 |

全部叠加时，两道 9 改对了，但最大项四次都返回数字，另有一道带标注的 10 答成了 40。没有一组可以替换修复版。[组合方案](compose-plan-v4.json) · [实现](compose_response_v4.py) · [权重核验](results/2026-12-16/response-v4/compose/build.json) · [逐项判定](results/2026-12-16/response-v4/compose/scores/selection.json)

## 混合监督能否保住已修好的题型

两个实验均从 `names` 加载，重新初始化 AdamW，使用相同顺序的 200 道训练题。对 128 道配对练习只监督数字和紧随其后的逗号换行，数字之前使用无围栏的多行 JSON 上下文。对原训练集的 32 道读数、24 道有标注差值和 16 道最大项监督整个 JSON 和结束符。两组各有 1,603 个监督词元，开发时仍由模型从第一个词元开始自由回答。[方案](anchor-plan-v4.json) · [实现](train_anchor_v4.py) · [判定](results/2026-12-16/response-v4/anchor/scores/selection.json)

| 学习率 | 结构 /24 | 无标注差值 /6 | 差值 /12 | 读数 /8 | 最大项 /4 | 主问题 /24 | 门槛 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1.75e-5 | 24 | 5 | 9 | 5 | 4 | 18 | 4/7 |
| 3.5e-5 | 24 | 5 | 11 | 5 | 4 | 20 | 5/7 |

第二组首次同时保住完整 JSON、4 道最大项和两项差值增量。它却把 `07-b` 的 30 答成 28，导致单点严格正确数和答值正确数都只有 5/8，低于基座的 6/8。这轮按方案停止，没有入选者。

## 一次读数复习后的开发判定

[追加方案](read-rehearsal-v4.json) · [训练与核对](read_rehearsal_v4.py) · [开发判定](results/2026-12-16/response-v4/reads/scores/selection.json) · [冻结指纹](results/2026-12-16/response-v4/candidate.json)

为验证两项单点退步能否同时恢复，从混合监督中排名第一的 `original` 开始，只把原训练清单的 32 道单点题各练一次。使用完整多行 JSON，重置优化器，学习率 `4e-6`。只跑一个配置。未复制开发题，未修改已有门槛。

| 开发条件 | 基座 | 补练前 | 补练后 | 最低要求 |
| --- | ---: | ---: | ---: | ---: |
| 无标注直接差值 | 4/6 | 5/6 | 5/6 | 5/6 |
| 全部直接差值 | 10/12 | 11/12 | 11/12 | 11/12 |
| 单点严格正确 | 6/8 | 5/8 | 7/8 | 6/8 |
| 单点答值正确 | 6/8 | 5/8 | 7/8 | 6/8 |
| 数值主问题单位 | 20/20 | 20/20 | 20/20 | 20/20 |
| 探针答值 | 16/24 | 18/24 | 18/24 | 16/24 |
| 探针单位 | 24/24 | 24/24 | 24/24 | 24/24 |

**开发通过 7/7，原始严格正确 22/24。** `09-a/b` 从 40 和 42 恢复到 41，两题来自同一组换色图。仍有两道主问题答错，`01-a` 的 10 答成 9，`07-b` 的 30 仍答成 28。开发结果的两项改善都涉及换色图，且已对同一开发集做过多次比较。它能支持选择候选，泛化表现另由独立集核验。

**核对回归资格。** 重载后的 48 条开发记录完全一致。冻结权重按原约定复测旧 v3，结构合格 48/48，格式化总分 41/48，最大项 16/16，无标注直接差值 3/8。三项得分均不低于基座，允许进入独立验收。相对于基座改对 7 道、改错 3 道。相比 `names` 总分没变，`01-a` 和 `07-a/b` 改对，`01-b` 和 `03-a/b` 改错。总分稳定仍可能有单题退化。[回归判定](results/2026-12-16/response-v4/reads/scores/regression.json) · [逐题明细](results/2026-12-16/response-v4/reads/scores/regression.jsonl)

## 用独立读数提示人工复核

[检查工具](review_chart_gaps.py)只接收三份模型原文，分别是直接差值、问题中的第一个量和第二个量。先检查三份 JSON 是否能解析、类型和单位是否合适，再核对顺序以及差值是否一致。这里只适用于问题明确第一个量不小于第二个量的场景。工具不读取图表真值，不向模型提示正确答案，不改写原始回复，也不参与开发或发布判定。

[离线复核](score_chart_review.py)先生成提示，再读取真值核对 `names` 的原始差值回答。使用已有读数探针，每题总共需要三次推理。线上使用时要额外生成两次回答，输入也必须提供对应的单点问题。

| 既有输入 | 直接答错 | 提示复核 | 提示中确实答错 | 误报 | 漏掉 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 开发 12 道差值 | 2 | 4 | 2 | 2 | 0 |
| 旧回归 16 道差值 | 5 | 5 | 5 | 0 | 0 |

合计 28 道需要复核 9 道。开发 `03-a/b` 的直接回答 50 是正确的，两个单点相减却为 52。若自动用后者替换，会把两道原本正确的题改错。旧回归 `05-b` 的正确值是 42，直接回答 30，单点相减 40，两者都错。这个检查能发现矛盾，无法判定该相信哪一个数。若三个输出碰巧一致地出错，工具会漏报。这两组数据已用于分析，不可据此承诺新数据没有漏报。[复核清单和误报](results/2026-12-16/response-v4/review/review.json)

## 复算和重跑

[独立输入冻结记录](results/2026-12-16/fresh-v4/input-freeze.json)记录了两次渲染的 51 份文件。冻结环境为 Python 3.12.14、Pillow 13.0.0。另用 Python 3.12.16 复渲染，51 个文件摘要和隔离结果全部相同，版本号不同使整份环境记录的指纹不同。验收始终使用原先冻结的输入。

### 只复算已有回答

在仓库根目录使用 Python 3.12，以下命令无需 GPU 和模型权重。最后一条会从预测原文单独输出待核对的差值题，不改变验收分数。将 `$reviewFile` 设为本地尚不存在的文件。

```powershell
$project = 'practice/chart-vlm'
$archive = "$project/results/2026-12-16/response-v4"
python -B -S "$project/score_fresh_v4.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Evidence mismatch' }
python -B -S "$project/score_chart_review.py" --root $archive --replay
if ($LASTEXITCODE -ne 0) { throw 'Review mismatch' }
python -B -S "$project/check_neighbour_v4.py" --root "$archive/neighbour" --replay
if ($LASTEXITCODE -ne 0) { throw 'Neighbour replay mismatch' }
python -B -S "$project/review_chart_gaps.py" --predictions "$archive/independent/candidate/predictions.jsonl" --count 16 --output $reviewFile
if ($LASTEXITCODE -ne 0) { throw 'Review failed' }
```

### 从已有权重重新推理

[训练记录](results/2026-12-16/response-v4/reads/train/read/train-receipt.json)保存各步样本编号和参数摘要，权重只保存在本机。沿用[原训练环境](README.md#首轮训练与发布复现)。下面从冻结权重重新生成三组回答，需要本地 `$adapter`、`$snapshot`、`$modelPython`、`$visionDeps`，原始渲染环境 `$renderPython`、`$font` 和新的工作目录 `$work`。先复算上一节，确认归档一致。使用原版本渲染器才能逐字节通过预检。

```powershell
$oldPath = $env:PYTHONPATH
try {
    $data = "$work/fresh-v4"
    $panel = "$data/data/holdout"
    $v4 = "$work/response-v4"
    $env:PYTHONPATH = $null
    & $renderPython -B "$project/build_fresh_v4.py" --output $data --font $font
    if ($LASTEXITCODE -ne 0) { throw 'Render failed' }
    if (Test-Path -LiteralPath $v4) { throw 'Use a new directory' }
    New-Item -ItemType Directory -Path $v4 -ErrorAction Stop | Out-Null
    foreach ($child in @('candidate.json','dev','train','scores','follow','compose','anchor','reads')) {
        Copy-Item -LiteralPath "$archive/$child" -Destination $v4 -Recurse -ErrorAction Stop
    }
    $env:PYTHONPATH = $visionDeps
    python -B -S "$project/score_fresh_v4.py" --root $v4 --data $data --adapter $adapter
    if ($LASTEXITCODE -ne 0) { throw 'Preflight failed' }
    foreach ($run in @('base','candidate','repeat')) {
        $extra = @()
        if ($run -ne 'base') { $extra = @('--adapter',$adapter) }
        & $modelPython -B "$project/run_baseline.py" --model-snapshot $snapshot --manifest "$panel/combined.jsonl" --output "$v4/independent/$run" @extra
        if ($LASTEXITCODE -ne 0) { throw 'Generation failed' }
    }
    python -B -S "$project/score_fresh_v4.py" --root $v4
    if ($LASTEXITCODE -ne 0) { throw 'Scoring failed' }
} finally {
    $env:PYTHONPATH = $oldPath
}
```

### 训练证据的边界

[最终候选](results/2026-12-16/response-v4/candidate.json)依次经历 `paired` 192 步、`names` 32 步、混合监督 `original` 200 步和单点复习 32 步，共 456 步。每次继续训练从上一次的适配器参数开始，重建优化器。全轮 10 次训练共 1,456 步，含未入选的对照组。矩阵拼接的三组实验没有参数更新。

若要重新训练，请先用 [build_balanced_v4.py](build_balanced_v4.py) 的 `--font`、`--fresh`、`--output` 重建两份训练清单。依次使用 [完整回答训练](train_response_v4.py)、[类别复习](train_follow_v4.py)、[混合监督](train_anchor_v4.py) 和 [单点复习](read_rehearsal_v4.py)。这些脚本针对已归档实验，检查前次运行的指纹。重新训练产生的新计时、收据和选择结果需要单独登记，不能期待它们和历史文件逐字节一致。以上离线复算只验证归档证据，无法单凭 GitHub 文件还原本机权重。
