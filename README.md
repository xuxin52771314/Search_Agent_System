# Search_Agent_System
Use Search to find links and snippets first, then Fetch full pages only when you need deeper details. It stays fast, saves context, and gives cited answers.

## AA Search API 本地评测

依据 [AA 官方方法](https://artificialanalysis.ai/methodology/search-api) 与 [公开榜单](https://artificialanalysis.ai/agents/search-api) 构建，2026-12-29 核对。用于同题比较产品版本，结果仅代表本地公开代理评测。仓库包含 [DeepSearchQA](https://huggingface.co/datasets/google/deepsearchqa) 900 题、[BrowseComp](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py) 1,266 题和 [AA-Omniscience Public](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public) 600 题，每题一个 JSON。缺少本地汇总缓存时，评测直接读取这些文件。

BrowseComp 使用上游编码，保留 canary。需要查看单题时，安装依赖后在本地运行 `.venv/bin/python datasets_aa.py --export-browsecomp`，文件会写入 Git 忽略的 `data/browsecomp.local/`。请勿将展开后的明文公开发布。

## 第一次运行

密钥读取顺序为已导出的环境变量、项目 `.env`、macOS 上的 `~/Library/Application Support/AA_banchmark/credentials.env`。提交前用 `.venv/bin/python key_guard.py` 检查待发布文件。在新仓库或克隆目录用 `.venv/bin/python key_guard.py --install` 安装本地提交检查。检查已知密钥格式与私有文件，仍需审阅暂存差异。不要上传明文 BrowseComp、原始运行记录或密钥文件。

使用 Python 3.12 或更新版本。在仓库根目录运行以下命令。

```sh
python3 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
.venv/bin/python bench.py prepare
```

可用 `--judge huayan` 让裁判使用华彦接口。默认裁判使用 OpenAI。密钥可直接使用环境变量或在项目的 .env 中设置，变量名见 .env.example。已导出的环境变量优先。主模型与无搜索基线使用 HUAYAN_API_KEY 请求 https://cn.huayanapi.com:27502/v1/responses 。裁判使用 OPENAI_API_KEY 和 OPENAI_BASE_URL，模型由 AA_JUDGE_MODEL 指定。默认搜索配置还需要 QUERIT_API_KEY。密钥不要写入 providers.toml、URL 或命令行。运行记录中会保留配置、答案、查询与来源 URL。

```sh
# 仅检查抽样和密钥状态，不调用服务
.venv/bin/python bench.py plan --full

# 每套各 1 题，比较无搜索与 Querit。run 会产生实际费用
.venv/bin/python bench.py run --name pilot

# 指定 3 组，每套 10 题，固定抽样
.venv/bin/python bench.py run --name compare10 --providers baseline querit exa --limit 10 --seed 42

# 单独排查 DeepSearchQA，单项不生成综合指数
.venv/bin/python bench.py run --name deep --suites deepsearchqa --providers querit --limit 20

# 全量 1700 题 × 2 组。先确认配额和费用
.venv/bin/python bench.py run --full --name full01 --providers baseline querit --workers 1

# 查看已完成结果，离线运行测试
.venv/bin/python bench.py report --name pilot
.venv/bin/python -m unittest -v
```

每个搜索任务可能产生多轮模型、搜索、网页请求，交卷后另用一次模型判分。workers 限制并发任务数，单个任务内可能同时调用多个工具。相同实验名不要开多个进程。出现错误后重跑原命令会跳过已评分任务，已落盘的未评分答案会直接交给裁判。若变更配置、任务或评测代码，使用新的 --name。

## 接入自家 API

在 providers.toml 复制 custom 段，修改段名、url、密钥环境变量名、鉴权头、query 和 count 对应的字段。支持 POST JSON，params 传固定参数，paths 指向结果数组，例如 results.result。每条结果用 url、link 或 href 字段提供原文链接。若使用其他协议，请调整 search_tools.py 的 Web.send 和 screen。按 [Querit 文档](https://www.querit.ai/en/docs/api/search) 预设返回字段，按标准按量价设为每千次 4 美元，实际合同价可调整 usd_per_1k。Exa 和 Tavily 没有预填价格。

## 评测口径

- 同一轮所有配置使用相同样本。主模型默认 gpt-5.6-luna，推理强度 medium，summary 为 auto。AA_MAX_OUTPUT_TOKENS 按华彦示例设为每次 2000，可能截断长推理或集合答案。若要对齐 AA 的 127999，请先确认端点支持再调整。裁判默认 gpt-5.6-luna、medium、127999。AA_CONTEXT 默认 400000 是本地上下文设置。baseline 仅一次无工具调用。
- [Stirrup](https://github.com/ArtificialAnalysis/Stirrup) 循环最多 25 轮，未 finish 记零。每次 web_search 请求 10 条，过滤后保留原生结构。web_fetch 只允许本题搜索结果，超时 15 秒，公开 HTTP(S) 标准端口，HTML 或纯文本，单页限制 4 MB 和提取后 12 万字符。网页错误反馈给模型。搜索限流、网络和服务端临时错误最多尝试 5 次，耗尽后中断待续跑。
- [DeepSearchQA](https://huggingface.co/datasets/google/deepsearchqa) 900 题，裁判输出预测项、参考项、匹配项数量，程序计算单题 F1 并平均。4 道 Set Answer 的空参考值按空集合处理，仅明确答无符合项可得分。
- [BrowseComp](https://github.com/openai/simple-evals/blob/main/browsecomp_eval.py) 在 1266 题中按种子抽 200 题，精确答案准确率。AA 选择的困难子集未确认，随机样本难度可能明显不同。
- [AA-Omniscience Public](https://huggingface.co/datasets/ArtificialAnalysis/AA-Omniscience-Public) 公开 600 题，六领域各 100，抽样轮换领域。按准确率计，拒答为零。AA 使用私有集。
- 三项均为 pass@1。百分制指数取三项宏平均，各占三分之一。仅在所有三套所选样本均完成时展示。AA 的私有提示词、完整污染清单、正文提取实现和具体配置无法完全核实，本项目自行实现对应规则，未实现 OpenAI 原生搜索特殊流程。

## 查看结果

runs/<实验名>/report.md 是对比表，summary.json 含详细指标，manifest.json 固定样本编号和评测配置。各配置目录按题保存答案、裁判说明、耗时、token 数、查询、链接和抓取状态。编号是本地数据数组从零开始的索引。汇总缓存与 runs/ 已忽略。prepare --refresh 会更新缓存，跨实验比较时应保留同一版本。

时间和费用也按题集等权汇总。实测耗时包含网页抓取和客户端开销。设置 AA_OUTPUT_TPS 后，估算秒数按模型输出 tokens 除以速率再加搜索调用耗时之和，工具并行时可能高估。根据实际费率设置 AA_INPUT、AA_CACHED、AA_OUTPUT（美元/百万 tokens）和 usd_per_1k（美元/千次搜索）。前轮历史按缓存价近似计费，合计不含裁判、失败重试和额外增值服务，缺少费率时显示 N/A。
