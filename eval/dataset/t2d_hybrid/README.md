# 2 型糖尿病混合检索评测集

本集包含 30 篇英文论文和 36 道中文单轮问题。32 道可回答题包括 26 道单文献题和 6 道跨文献题，另有 4 道无答案题。可回答题共标注 39 个证据组，覆盖试验名称、近义表达、数值、受试人群、时间点、组间差异和否定结论。

[文献清单](documents.json)固定了 PDF 文件名、DOI、SHA-256 和下载地址。[题目与标注](single_turn.json)包含问题、参考答案、标签和证据。当前工作区的 PDF 位于 `runtime/eval/t2d_hybrid/pdfs/`。复跑时按清单核对 PDF 哈希，并使用同一批文件建索引。

## 跨文档 v2

[新版跨文档题集](cross_document_v2.json)复用原跨文档实验的 12 份 PDF，保留 v1 的题目与历史结果。v2 有 16 题，按下列类别单独汇报路由准确数、证据覆盖和回答完整性。

| 类别 | 题数 | 检查内容 |
|---|---:|---|
| `basic` | 4 | 从两篇论文分别定位方法、时间或指标口径 |
| `comparison` | 4 | 按题目要求核对两项数值、主要终点或显著性 |
| `synthesis` | 2 | 三篇结果合并，或区分 TIR 水平与变化量 |
| `comparison_limits` | 2 | 说明不同指标、单位或人群下能否直接比较 |
| `qa_control` | 4 | 即使选了多篇，只问一篇时仍以普通 QA 为预期 |

- `document_keys` 仅用于设置会话可检索的范围。提问时只把 `question` 送进问答接口，`expected_task_type`、参考答案和证据均用于事后评分。
- `gold_evidence[].claim` 写明必须支持的事实。每组的 `alternatives` 可记录摘要、正文或表格中的等价证据，命中任何一个只算一组。日期、单位、指标、对照和方向按题意判定。
- 自动结果以冻结的 PDF 页码和原文片段做严格匹配。人工另报核心事实覆盖和答案完整性，允许核实后接受来自其他页的等价片段。只有文件名、页码或接近的数值不计证据。对于比较边界题，依据来自论文，能否直接比较的结论按答题推理单独判断。
- 当前 29 组证据的 52 处标注均以清单固定的本地 PDF 核对。题目之间有共享论文和事实，用于对照不同任务难度与路由，样本量不足以据此估计整个项目的准确率。新旧题集的总体分数采用不同分母。
- 已有本地端到端启动器可选 `--dataset v2`；保留原 12 份索引时可同时传入 `--reuse-indexes-from` 指向原运行目录。续跑读取原题集版本并校验哈希。旧的离线检索脚本照常使用 v1。

## 评测链路

30 篇 PDF 全部建在同一个评测知识库。所有题都搜索全库。`document_key`、`document_keys`、`gold_pages`、`gold_evidence` 和参考答案仅供评分。每题给检索器的文本是 `question`。

| 阶段 | 保存内容 | 主要指标 |
|---|---|---|
| 稠密 Top20 | 问题向量检索的有序候选和耗时 | Hit@20、MRR@20、Recall@20 |
| 稀疏 Top20 | 使用同一问题文本走稀疏检索的有序候选和耗时 | Hit@20、MRR@20、Recall@20 |
| 两路候选并集 | 去重后的候选及各自路由和原始名次 | Union Recall、两路证据重合和各路独有证据 |
| RRF Top5 | 以文本块 ID 融合去重后的有序候选 | **Hit@5、MRR@5、Recall@5**，以及跨文献 Full Evidence Rate@5 |
| 实际生成上下文 | LLM 实际拿到的有序 5 块及答案和引用 | 同一套检索指标，另报引用准确性、回答完整性、无答案题错误作答率 |

消融对比采用 Dense Top5、Sparse Top5、RRF Top5。Dense 和 Sparse 的 Top5 从各自 Top20 截取。固定语料哈希、切片、向量模型、索引、问题文本、RRF 参数、LLM 和提示词，记录各阶段 P50/P95 延迟。若评测实际运行链路启用了父块展开、阈值、重排或其他上下文筛选，需记录开关及配置，并保留 RRF Top5 与最终上下文两份快照。稠密或稀疏分支出现错误时应记录错误与降级状态。

## 证据与评分

- 证据以 **PMCID、PDF 从 1 开始的物理页码、原文片段** 定位。导出的候选要从系统文档 ID 映射到 PMCID，并携带文本及页码。对跨页块，使用页级原文映射或来源锚点核对片段所在页。单有文档或页命中时不计证据命中。
- 每个证据组代表一个答案所需的事实。`alternatives` 表示该事实可由任一等价片段支持，同一证据组重复出现只算一次。标注按固定 PDF 定位。接入具体切片方案后，可用来源锚点生成证据组到块 ID 的映射。
- **Hit@K** 取前 K 块是否命中任一证据组，命中为 1，否则为 0。**MRR@K** 取前 K 块首个命中块名次的倒数；前 K 块没有命中则记 0。**Recall@K** 取前 K 块命中的不同证据组数除以该题所需证据组数。三项均先逐题计算，再对 32 道可回答题取宏平均。
- **Full Evidence Rate@5** 统计 6 道跨文献题中，前 5 块找齐所有必需证据组的比例。例如 T2D-029 有两组证据，若仅在第 2 名找到一组，该题 Hit@5=1、MRR@5=0.5、Recall@5=0.5，且未找齐。
- **Union Recall** 对两路 Top20 合并去重后的整个候选池计算证据覆盖率，候选池没有统一排名。证据从并集到 RRF Top5 丢失的情况应逐题保留。
- 无答案题从正例检索指标的分母中排除。生成端单独报告 **错误作答率**，即对所问人群、比较、终点或时间点给出无证据结论的题数除以 4。正确指出原文只报告了相近条件可以算成功。

独立入口 `eval.runners.t2d_hybrid` 复用证据评分函数和应用的 Milvus、RRF、父块回填、重排及普通问答 Prompt。每次冻结 30 篇的生效代次，使用原始问题作为单轮检索 Query。

## 运行

先按项目 README 启动 DocRAG 和 MongoDB。评测脚本复用已运行的 Milvus 服务。在本机 Windows 使用共享 Milvus 子进程时，从 PowerShell 找到它的实际监听端口，再运行试评：

```powershell
Set-Location E:\DocRAG
conda activate docrag
$env:HF_HUB_CACHE = 'C:\Temp\docrag-pdf-review-qa\hf-cache'
$milvus = Get-CimInstance Win32_Process -Filter "name = 'python.exe'" |
  Where-Object CommandLine -match 'services\.milvus_runtime'
$port = (Get-NetTCPConnection -State Listen -OwningProcess $milvus.ProcessId).LocalPort
python -m eval.runners.t2d_hybrid --kb-name test --milvus-url "http://127.0.0.1:$port" --case-id T2D-001 --case-id T2D-027 --case-id T2D-033
```

省略 `--case-id` 可运行全部 36 题。加 `--retrieval-only` 可只跑到重排后的上下文。每次运行输出到 `eval/runs/t2d_hybrid/`，包含冻结配置、逐题候选和汇总。生成运行会额外保存可送入 `eval.runners.judge --input` 的 `results.json`。

若生成服务暂不可用，可先完成检索评测。恢复后用 `python -m eval.runners.t2d_hybrid --generate-from <检索运行目录>` 复用已保存的送模上下文补跑生成，无需重新查询 Milvus。

中断的检索运行可用 `--resume <检索运行目录>` 续跑，同时传入原运行的 `--retrieval-only`、知识库和 CPU 线程设置，以及当前 Milvus 地址。脚本校验语料、索引代次及相关实现后跳过已完成题目，并按批次记录延迟。

跨文献试验可用 `python -m eval.runners.t2d_cross_document --baseline <检索运行目录> --milvus-url <本地监听地址>` 复跑。6 道题的子查询只从原问题拆出，分别检索全库并重排，最终仍最多选 5 个父块。试验输出包含逐题证据覆盖、总体完整命中数和耗时。

带 `--single-document` 可跑单文档问答基线。评测用每题的 `document_key` 模拟用户已选定的 PDF，两个召回分支只能搜索该 PDF；页码和证据片段仍只用于评分。没有指定文档的无答案题和跨文献题保持在全库评测范围。

带 `--cross-document` 可跑跨文档的指定范围基线。评测用每题的 `document_keys` 模拟用户已选定的 2–3 篇 PDF，稠密和 BM25 均限定在该范围，仍使用原始问题和 5 块上下文。结果可与原全库运行中相同的 6 道题配对比较。

## 结果检查

优先检查四类失败：两路并集缺证据，候选有证据但 RRF Top5 丢失，RRF Top5 有证据但最终上下文遗漏，以及上下文有证据但回答或引用出错。按单文献、跨文献、问题标签分别报告样本数与指标。

当前证据集中在 PDF 前两页，包含部分摘要与正文的等价证据。题集适合检验基本召回和融合。未覆盖表格深层检索，也尚未穷尽正文中所有等价句。若系统找到可支持同一结论的合法正文片段，应在盲审后记录为新证据版本，旧版本结果继续保留。

可以用 PowerShell 复核本地 PDF 与清单是否一致。

```powershell
$documents = Get-Content -Raw eval/dataset/t2d_hybrid/documents.json | ConvertFrom-Json
foreach ($document in $documents) {
    $file = Join-Path runtime/eval/t2d_hybrid/pdfs $document.filename
    if ((Get-FileHash -LiteralPath $file -Algorithm SHA256).Hash -ne $document.sha256) {
        throw "PDF hash mismatch: $file"
    }
}
```
