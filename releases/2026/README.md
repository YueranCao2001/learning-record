# 2026 大模型学习资料

[**下载全部资料 · ZIP**](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Library-2026.zip)　/　[一页看完六个项目 · PDF](LLM-Engineering-Portfolio-2026.pdf)　/　[工程项目集 · 7 页 PDF](LLM-Engineering-Delivery-2026.pdf)　/　[校验文件](SHA256SUMS.txt)

## 选择阅读方式

| 想了解什么 | 从哪里开始 |
| --- | --- |
| 六个项目解决了什么问题，关键结果如何 | [单页概览](LLM-Engineering-Portfolio-2026.pdf)汇总六组结果，附原文入口 |
| 如何设计对照实验，又怎样解释失败 | [下载交互项目集](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Engineering-Delivery-2026.html)查看指标、错例与技术取舍，或阅读[七页打印版](LLM-Engineering-Delivery-2026.pdf) |
| 怎样从一个技术问题找到相关笔记 | [下载交互学习地图](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Learning-Atlas-2026.html)，按主题查找 111 篇笔记、6 个项目及 69 份工程资料 |
| 直接在 GitHub 阅读 | [学习地图](../../topics/README.md)　/　[项目导览](../../practice/README.md)　/　[报告与协议](../../topics/reports.md)　/　[年度复盘](../../annual/2026.md) |

两份 HTML 都可以直接用浏览器打开。下载 ZIP 后先解压，打开名称含 **Learning-Atlas** 的网页即可检索。交互与图表可离线使用，跳转到仓库原文时需要联网。

[![交互学习地图预览，点击查看原图](LLM-Learning-Atlas-2026-index.png)](LLM-Learning-Atlas-2026-index.png)

[图表画廊](LLM-Learning-Atlas-2026-figures.png)　/　[项目案例](LLM-Learning-Atlas-2026-case.png)　/　[早期六项目导览长图](LLM-Project-Summaries-2026.png)

## 文件与版本

完整资料包包含两份交互网页、两份 PDF、四张预览图、六份历史更新文件，另附阅读说明和校验清单。包内清单用于核对这 14 个文件，仓库中的 [SHA256SUMS.txt](SHA256SUMS.txt) 还包含完整 ZIP 的校验值。项目源码和每日笔记全文可从[仓库首页](../../README.md)访问。

<details>
<summary>历史版本与 Git 增量文件</summary>

两个版本的内容均已合入主分支。阅读当前版本无需应用补丁。早期项目导览中的 practice/README.md 已经由新版替代。

| 版本 | 更新内容 | 文件快照 | 补丁 | Git 增量包 |
| --- | --- | --- | --- | --- |
| [项目摘要 · 4ee742b](https://github.com/YueranCao2001/learning-record/commit/4ee742b) | 早期导览及六张项目图 | [ZIP](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Project-Summaries-2026.zip) | [PATCH](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Project-Summaries-2026.patch) | [BUNDLE](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Project-Summaries-c6fbc9e.bundle) |
| [学习地图 · 6f03ba0](https://github.com/YueranCao2001/learning-record/commit/6f03ba0) | 分类检索、项目文档与配图 | [ZIP](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Learning-Atlas-2026.zip) | [PATCH](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Learning-Atlas-2026.patch) | [BUNDLE](https://github.com/YueranCao2001/learning-record/raw/refs/heads/main/releases/2026/LLM-Learning-Atlas-6f03ba0.bundle) |

两个 ZIP 仅含对应版本的更新内容。恢复 Git 历史时，项目摘要包依赖 3bc4aa6，包内提交 c6fbc9e 与公开提交 4ee742b 文件树相同、提交标识不同。学习地图包依赖公开提交 4ee742b。请分别在具备相应基线的仓库中用 `git bundle verify` 检查，不能把两包直接串接。

</details>
