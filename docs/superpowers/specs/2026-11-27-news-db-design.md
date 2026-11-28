# news_db 设计文档

**面向周/月频世界经济与大宗商品模型的 30 年新闻、事件与官方文本数据库**

- 日期：2026-11-27
- 状态：草案，待用户审阅
- 范围：1996–2026，中国 / 美国 / 日本 / 欧洲

## 1. 目标

为周/月频世界经济与大宗商品配置模型提供一套可点时点对齐的本地数据库，包含四类数据：

1. **叙事面板**：约 25–35 家媒体的标题、首段、正文，尽量连续覆盖 1996–2026
2. **结构化事件**：GDELT、ICEWS、Global Trade Alert、制裁库、冲突库、政治指标，统一为日度事件表
3. **官方发布日历与政策文本**：中国各部委、Fed、ECB、BOJ 等的统计发布、公告、会议纪要、发布会
4. **市场与宏观序列**：商品价格、运价指数、汇率、宏观数据

所有数据源免费（允许免费注册的 API key）；本地 GPU 做 embedding 与粗分类；细抽取用 GLM-5.3-Flash，走用户已有的 GLM Coding Plan（包月额度）——由管线以无头方式调用本机已配置好的 `claude` CLI 完成，项目内不保存任何模型 API key，也不走按量计费接口。

## 2. 约束与决策记录

| 项 | 决定 |
|---|---|
| 数据源预算 | 纯免费源；接受 1996–2015 全文覆盖稀疏 |
| 模型频率 | 周/月频；数据库存日度，按周/月聚合成特征表 |
| 商品范围 | 能源、金属矿产、农产品、软商品与新能源金属；运价与汇率在范围内 |
| 路线 | 混合分层：结构化事件骨架 + 小而连续的叙事面板 |
| 抽取层 | 规则 + BGE-M3 embedding 过滤 → 本地 Qwen3-4B 粗分类 → GLM-5.3-Flash 细抽取（Coding Plan 额度，经 `claude -p` 无头 worker，每组 25 篇） |
| 更新节奏 | 周增量 + 月增量，cron 驱动 |
| 硬件 | RTX 3050 6 GB（约 4 GB 可用）、16 核 CPU、29 GB 内存、270 GB 可用磁盘 |
| 运行环境 | Python 3.12（uv 管理）、Parquet + DuckDB、无数据库服务 |
| 预计体量 | 落盘 25–40 GB；CC-NEWS 按月流式过滤，每月 130–690 个约 1 GB 的 WARC（130–690 GB 流量，直连约 10 MB/s → 4–21 小时/月），磁盘只落面板正文，进程常驻内存约 120 MB |
| 预计模型成本 | 0 元 API 账单：细抽取走 GLM Coding Plan 额度，30 万篇回填约 2.9 亿 token（Pro 档一周额度的 10–15%）；月增量几百篇可忽略 |

## 3. 非目标

- 不抓 FT / WSJ / 日文报纸 / Le Monde 等付费全文；不用 Factiva / Nexis / ProQuest
- 不做 100–300 家的全量全文面板
- 不存 GDELT 15 分钟粒度记录；在 BigQuery 端聚合到日度后导出
- 不预翻译全文
- 不做实时或日内更新
- Wayback 全量回填不在范围内（阶段 4 可选，仅对选定源定向回填）

## 4. 架构

一个 Python 包 `news_db`，CLI 入口 `python -m news_db <cmd>`，数据落在 `data/` 下的 Parquet，用 DuckDB 查询。

### 4.1 模块

| 模块 | 职责 | 依赖 |
|---|---|---|
| `sources/` | 源注册表 `registry.yaml`：id、层级、区域、语言、传输方式、起始日期、更新节奏、许可备注；是所有下游的单一真相 | 无 |
| `ingest/` | 五种传输实现：`bulk_file`、`api`、`site_archive`、`ccnews`、`wayback`（可选） | `sources/`、`store/` |
| `extract/` | 归一化、规则打标、embedding 过滤、本地粗分类、细抽取（`claude -p` worker → GLM-5.3-Flash） | `store/` |
| `store/` | 表定义、Parquet 读写、DuckDB 视图 | 无 |
| `features/` | 周/月聚合器，产出特征表 | `store/` |
| `update/` | 水位线、增量运行器、运行记录、cron 入口 | `ingest/`、`extract/`、`features/` |
| `validate/` | 解析器 fixture、已知事件命中、连续性、点时点检查 | 全部 |

### 4.2 目录结构

```
news_db/
  pyproject.toml
  .gitignore                  # 忽略 data/、模型缓存、API key
  src/news_db/
    __main__.py
    cli.py
    config.py                 # 路径、模型名、从环境变量读 API key
    sources/registry.yaml
    ingest/
      bulk_file.py  api.py  site_archive.py  ccnews.py  wayback.py
    extract/
      normalize.py  rules.py  lexicon.yaml  embed.py  coarse.py  fine.py
      taxonomy.yaml  prompts/
    store/
      schema.py  io.py
    features/
      aggregate.py
    update/
      runner.py  watermarks.py
    validate/
      checks.py  fixtures/  test_*.py
  data/                       # gitignored
    raw/  articles/  official/  events/  series/  features/  runs/
  docs/superpowers/specs/
```

### 4.3 CLI 命令

| 命令 | 作用 |
|---|---|
| `news_db init` | 创建 `data/` 目录结构、DuckDB 视图、`watermarks` 表 |
| `news_db backfill --source <id> [--from D --to D]` | 单源回填，可指定区间 |
| `news_db update --weekly \| --monthly` | 按水位线增量；随后自动跑抽取与特征 |
| `news_db extract --stage normalize\|rules\|embed\|coarse\|fine [--since D]` | 单独跑某一步抽取 |
| `news_db features --freq weekly\|monthly` | 重建特征表 |
| `news_db validate` | 跑全部检查，输出报告 |
| `news_db report` | 去重率、语言分布、相关比例、细抽取进度与 Coding Plan token 用量 |

### 4.4 数据流

```
registry.yaml
   │
   ▼
ingest (bulk_file | api | site_archive | ccnews)
   │  raw/<source>/y=YYYY/m=MM/*.parquet
   ▼
extract.normalize  → articles / official_docs
extract.rules      → rule_hits
extract.embed      → relevant_score
extract.coarse     → 粗标签（本地 4B）
extract.fine       → events_extracted（claude -p worker → GLM-5.3-Flash，Coding Plan 额度）
   │
   ▼
features.aggregate → features_weekly.parquet / features_monthly.parquet
```

外部已编码事件（GDELT、ICEWS 等）由 `ingest` 直接写入 `events_coded`，不经过 `extract`。

## 5. 数据模型

所有表为 Parquet（zstd），按 `year/month` 分区，通过 DuckDB 视图查询。两条不变量：

- 每条记录都带 `published_at`（带时区）和 `retrieved_at`
- 每条抽取事件都带 `extractor_version` 和 `prompt_version`

### 5.1 表定义

**articles**（叙事面板）

| 字段 | 说明 |
|---|---|
| `article_id` | 主键，`source_id + 规范化 URL` 的稳定哈希 |
| `source_id` | 注册表 id |
| `url` | 规范化后 URL（去 utm_* 等） |
| `title, lead, body` | 正文可为空（NYT 只有标题/首段/关键词） |
| `keywords` | 源自带的标签/关键词列表 |
| `lang` | 语言识别结果 |
| `published_at` | 带时区 |
| `retrieved_at` | 抓取时间 |
| `relevant_score` | 规则分与 embedding 相似度的组合 |
| `stage` | `raw / normalized / filtered / coarse / fine / needs_review` |

**official_docs**（官方文本）

| 字段 | 说明 |
|---|---|
| `doc_id` | 主键 |
| `agency, country` | 机构与国家 |
| `doc_type` | `release / statement / minutes / presser / notice / speech` |
| `title, body` | 全文 |
| `published_at, retrieved_at, url` | |
| `scheduled` | 是否为日历驱动的固定发布 |
| `release_series_id` | 对应 `release_calendar` 的序列（如 `cn_cpi_mom`） |
| `policy_stance` | 抽取结果：`hawkish / dovish / easing / tightening / restrictive / expansive / neutral` |

**events_coded**（外部已编码事件，统一模式）

| 字段 | 说明 |
|---|---|
| `source_event_id` | 原始事件 id |
| `scheme` | `gdelt1 / gdelt2 / icews / gta / gsdb / acled …` |
| `event_date` | 日度 |
| `actor_country, action_country` | ISO-3 |
| `event_code` | 原始编码（CAMEO、GTA 类型等） |
| `event_label` | 统一后的可读标签 |
| `sector, sub_topic` | 映射到第 7.3 节词表 |
| `goldstein, tone, mentions` | 原始标量 |
| `raw` | 原始记录 JSON（可选列） |

**events_extracted**（我们抽取的事件）：见 7.2。

**series**

| 字段 | 说明 |
|---|---|
| `series_id, freq` | 日 / 周 / 月 |
| `obs_date` | 观测期 |
| `value` | 数值 |
| `release_date` | 该值首次发布日期（点时点用） |
| `vintage` | 版本标记；同一 `obs_date` 可有多版本 |
| `unit, source_id` | |

**release_calendar**

| 字段 | 说明 |
|---|---|
| `release_series_id, agency, country` | |
| `scheduled_date` | 计划发布日期 |
| `actual_date` | 实际发布日期（回填后） |
| `name` | 如 "CPI"、"FOMC"、"Tankan" |

**watermarks**

| 字段 | 说明 |
|---|---|
| `source_id` | 主键 |
| `last_success_at` | 最近成功运行时间 |
| `last_published_at` | 已覆盖的最晚发布日期 |
| `cursor` | 分页游标或 BigQuery 位置 |

**ingest_runs**

| 字段 | 说明 |
|---|---|
| `run_id, source_id, started_at, finished_at` | |
| `status` | `success / partial / failed` |
| `records, error` | 记录数、错误信息 |

## 6. 数据源

注册表中每个源有：`id, layer(A|B|C|D), region, lang, transport, start_date, cadence, license_note, access`（`access` 记录是否需要免费注册的 key）。

### 6.1 A 层：结构化事件与指数（零爬虫）

| id | 源 | 覆盖 | 传输 | 落地方式 | access |
|---|---|---|---|---|---|
| `gdelt1-events` | GDELT 1.0 事件表 | 1979–至今，日度 | bulk_file | 年度 CSV ZIP，按 `SQLDATE ≥ 1996` 且 actor/action 国家 ∈ 中美日欧过滤 | 无 |
| `gdelt2-agg` | GDELT 2.0 聚合 | 2013/2015–至今 | api (BigQuery) | SQL 聚合：日 × 行动国 × 对象国 × CAMEO 码 × 主题 → 事件数、平均语调、提及数 | Google 账号 |
| `gdelt2-theme-events` | GDELT 2.0 主题子集 | 同上 | api (BigQuery) | 仅导出主题命中的原始事件（tariff、sanction、export、oil、gas、crop、mineral、port 等） | Google 账号 |
| `icews` | ICEWS | 1995–2020 | bulk_file | Harvard Dataverse 年度 ZIP | 无 |
| `gta` | Global Trade Alert | 2008–至今 | bulk_file | CSV 导出 | 免费注册 |
| `gsdb` | Global Sanctions Database | 1950s–至今 | bulk_file | XLSX | 无 |
| `ties` | TIES 制裁库 | 1971–2000 | bulk_file | CSV | 无 |
| `ofac-actions` | OFAC Recent Actions | 2003–至今 | site_archive | 列表页按日期抓 | 无 |
| `eu-sanctions-map` | EU Sanctions Map | 2000s–至今 | api | 数据集导出 | 无 |
| `opensanctions` | OpenSanctions | 聚合 | bulk_file | 定期全量导出 | 无 |
| `acled` | ACLED | 2018–至今 | api | API（按国家） | 免费 key |
| `ucdp-ged` | UCDP GED | 1989–至今 | bulk_file | CSV | 无 |
| `vdem` | V-Dem | 1789–至今 | bulk_file | CSV（国家-年） | 无 |
| `dpi` | Database of Political Institutions | 1975–至今 | bulk_file | CSV | 无 |
| `reign` | REIGN | 1950–至今 | bulk_file | CSV（国家-月） | 无 |
| `manifesto` | Manifesto Project | 1945–至今 | bulk_file | CSV | 免费注册 |
| `epu` `tpu` `wui` | 不确定性指数 | 1985+ / 1985+ / 1950s+ | bulk_file | XLSX | 无 |

GDELT 2.0 不存 15 分钟记录；事件本身只有日度精度（`SQLDATE`），15 分钟是加工批次时间，不用。

### 6.2 B 层：叙事面板（抓原文）

2016-08 起统一用 `ccnews` 传输（Common Crawl CC-NEWS 月度 WARC，按域名过滤）；2016 前按"2016 前的来源"列走 `api` 或 `site_archive`。

CC-NEWS 事实（2026-11-28 核实）：文件清单来自 `crawl-data/CC-NEWS/YYYY/MM/warc.paths.gz`（匿名 S3 列表已关闭）；`data.commoncrawl.org` 的 robots.txt 只针对爬虫、欢迎 HTTPS 下载；本机经代理仅 0.2 MB/s，直连约 10 MB/s，所以该主机不走代理。每个 WARC 约 1 GB，每月 130–690 个，2016-08 → 2026-11 全量约 4.7 万个文件（≈47 TB 流量，单进程约 60 天），按月分批、可断点续跑（`data/runs/ccnews_done.txt`），不同月份可多进程并行。

| 区域 | id / 媒体 | 2016 前的来源 | 起始 | 语言 |
|---|---|---|---|---|
| 英美 | `guardian` The Guardian | API | 1999 | EN |
| 英美 | `nyt` The New York Times | Article Search API（标题/首段/关键词，无正文） | 1996 | EN |
| 英美 | `bbc` BBC News | 站内档案 | 1997 | EN |
| 英美 | `politico` Politico | 站内档案 | 2007 | EN |
| 中国 | `peoples-daily` 人民日报电子版 | 站内电子版 | 1996 | ZH |
| 中国 | `xinhua` 新华网 | 站内 | 2000s | ZH |
| 中国 | `china-daily` China Daily | 站内 | 2000s | EN |
| 中国 | `caixin` 财新（公开部分） | 站内 | 2010s | ZH |
| 中国 | `scmp` South China Morning Post | 站内 | 2000s | EN |
| 中国 | `global-times` Global Times | 站内 | 2010s | EN |
| 日本 | `nikkei-asia` Nikkei Asia | 站内（部分付费，只取公开部分） | 2013 | EN |
| 日本 | `japan-times` The Japan Times | 站内 | 1999 | EN |
| 日本 | `mainichi-en` Mainichi English | 站内 | 2000s | EN |
| 日本 | `kyodo-en` Kyodo English | 站内 | 2010s | EN |
| 日本 | `nhk-world` NHK World | 站内 | 2010s | EN |
| 欧洲 | `el-pais` El País | hemeroteca 站内档案 | 1976 | ES |
| 欧洲 | `zeit` Die Zeit | 站内档案 | 1946 | DE |
| 欧洲 | `spiegel` Der Spiegel | 站内档案（部分付费，只取公开部分） | 1947 | DE |
| 欧洲 | `le-monde` Le Monde | 站内（部分付费） | 2000s | FR |
| 欧洲 | `faz` FAZ | 站内（部分付费） | 2000s | DE |
| 欧洲 | `euractiv` Euractiv | 站内 | 1999 | EN |
| 欧洲 | `euobserver` EUobserver | 站内 | 2000–2024 | EN |
| 欧洲 | `dw` Deutsche Welle | 站内 | 2000s | EN/DE |
| 欧洲 | `euronews` Euronews | 站内 | 2000s | EN |

Reuters、AP 不做支柱源；CC-NEWS 中按域名顺带收录，不单独回填。

### 6.3 C 层：官方发布日历与政策文本

每条记录标 `scheduled`（真：日历驱动的统计发布；假：公告/会议/发布会）。`release_calendar` 表存固定日程；`official_docs` 存全文。

| 区域 | id 前缀 | 机构与内容 |
|---|---|---|
| 中国 | `cn-` | 统计局（月度数据、PMI）；海关总署（月度进出口）；央行（金融统计数据、社融、货政委例会、降准降息、每日 OMO）；外管局（外储、结售汇）；财政部（收支、国债、专项债）；发改委（发布会、价格）；商务部（周度发布会）；生态环境部（督察、限产）；能源局；农业农村部；工信部；住建部；金监总局；证监会；国务院（国常会、政策文件、政治局会议、中央经济工作会议、两会） |
| 美国 | `us-` | Fed（FOMC 声明/纪要/会议记录/演讲）；Treasury（制裁、再融资）；BLS / BEA / Census（数据发布）；EIA（STEO、WPSR）；USDA（WASDE、PSD）；USTR（301 等）；BIS（出口管制） |
| 日本 | `jp-` | BOJ（会议、纪要、展望报告、Tankan）；财务省（贸易、干预）；内阁府（GDP、月例经济报告）；METI |
| 欧盟 | `eu-` | ECB（会议、纪要、发布会）；Eurostat（发布日历）；DG TRADE（反倾销/反补贴）；Commission Press Corner；Council conclusions |

### 6.4 D 层：市场与宏观序列

| 组 | 源 | 频率 | 传输 | access |
|---|---|---|---|---|
| 商品 | World Bank Pink Sheet（1960+）、IMF PCPS、USDA PSD、USDA WASDE、USGS MCS、JODI、EIA、SHFE/INE | 月 / 日 | bulk_file / api | EIA、USDA、JODI 需免费 key |
| 商品（待验证） | LME 历史价格 | 日 | — | 免费历史源待验证，不行用 FRED/DBnomics 替代 |
| 运价 | SCFI（上海航运交易所）、Harpex、Freightos FBX、Drewry WCI、UNCTAD Review of Maritime Transport | 周 / 年 | site_archive / bulk_file | 无 |
| 运价（待验证） | BDI 历史 | 日 | — | 免费历史源待验证 |
| 汇率/宏观 | FRED、DBnomics（IMF IFS/DOT、Eurostat、OECD、BIS）、ECB 参考汇率、PBoC 中间价、UN Comtrade、Eurostat Comext | 日 / 月 / 年 | api / bulk_file | FRED 免费 key |

### 6.5 已知约束

- NYT 用 Article Search API 按日期窗口 + 版面/关键词过滤（Archive API 翻页有限）
- Guardian 开发 key 500 次/天，1999–2026 回填约 2–3 周
- 人民日报电子版约 100 万次页面请求，≤ 2 req/s，约 6 天
- GDELT 2.0 BigQuery 扫描量先抽样一周核实；免费额度 1 TB/月，超出分月跑
- 站点抓取遵守 robots.txt，≤ 2 req/s，带可识别 UA

## 7. 抽取管线

### 7.1 五步

文章走 1–5；官方文件走 1、3、5，并额外抽取 `policy_stance`。

| 步 | 实现 | 输入 → 输出 | 保留比例 |
|---|---|---|---|
| 1 归一化 | trafilatura 抽正文；fastText 识别语言；规范化 URL；去重（同 URL + 标题 simhash 近重复 + 同日同源） | raw → `articles` / `official_docs` | 100% |
| 2 规则打标 | `lexicon.yaml`：EN/ZH/JA 约 300–500 个词/短语，命中板块与事件词 | `articles` → `rule_hits` | — |
| 3 embedding 过滤 | BGE-M3 向量与各子主题原型（每子主题 30–50 条示例句的均值）算余弦相似度；`relevant_score = max(规则归一分, 最高余弦相似度)`，`≥ 0.5` 进入下一步（阈值在标注集上校准） | 本地 GPU，约 300 篇/秒 | 约 5–10% |
| 4 本地粗分类 | Qwen3-4B-Instruct（GGUF Q4_K_M，llama.cpp），严格 JSON 输出 `is_event, sector, sub_topic, direction, is_opinion`；JSON 解析失败或 `confidence < 0.6` 标 `needs_review`，不进入细抽取 | 本地 GPU，约 1–2k 篇/小时 | 约 3–5% |
| 5 细抽取 | GLM-5.3-Flash（`glm-5.3-flash`）：`fine.submit` 把待抽取项按 25 篇一组写成工单（`data/runs/fine/<组id>/items.jsonl`）；`fine.run` 对每组启动一次无头 `claude -p --safe-mode --model glm-5.3-flash --tools ""`（系统提示 = `fine_system.md` + 分类表，工单走 stdin），输出 JSON 数组；`fine.collect` 校验/归一化后写表。组是工作队列：额度用尽（`429 Limit Exhausted`）即停，下次 `fine-run` 续跑；单条最多 3 次尝试后标 `errored` | 约 900 输入 + 150 输出 token/篇（系统提示摊到 25 篇）；2 组并行，每组 1–2 分钟 | — |

第 3 步规则分和 embedding 分都低的记录直接归档为 `filtered`，不进 LLM。细抽取输入 = 标题 + 首段 + 正文前 300 词。所有进入细抽取的都走 API，不做"本地优先 + API 兜底"。

### 7.2 事件模式 `events_extracted`

| 字段 | 说明 |
|---|---|
| `event_id` | 主键 |
| `article_id` 或 `doc_id` | 来源外键 |
| `published_at` | 继承自来源 |
| `sector, sub_topic` | 见 7.3 |
| `event_type` | `announcement / decision / data_release / disruption / rumor / analysis` |
| `actor_country, actor_entity` | ISO-3 + 实体名（原文 + 英文） |
| `target_country, target_entity` | 同上 |
| `instrument` | 标的：`crude / copper / container_40ft / USDJPY / HS:xxxx …` |
| `direction` | `bullish / bearish / tightening / easing / restrictive / expansive / neutral` |
| `magnitude_value, magnitude_unit` | 数值与单位（`%`、`mb/d`、`t`、`USD bn`、`bps`） |
| `status` | `announced / decided / implemented / rumor / retracted` |
| `effective_date` | 生效日（可空） |
| `policy_stance` | 仅官方文件：`hawkish / dovish / easing / tightening / restrictive / expansive / neutral` |
| `confidence` | 模型自报 0–1 |
| `extractor_version, prompt_version` | 回溯用 |

### 7.3 主题词表（`taxonomy.yaml`，三层）

- **板块**：`energy / metals_minerals / agriculture / softs_newenergy / freight / fx / macro / trade_policy / geopolitics`
- **子主题**（举例，完整版在 YAML）：
  - energy：`supply_disruption, opec_quota, inventories, refining_outage, lng, coal, power, strategic_reserve`
  - metals_minerals：`mine_disruption, export_restriction, smelter_curtailment, inventory, china_demand, battery_metals`
  - agriculture：`weather, crop_condition, export_ban_quota, state_purchases, crop_report, livestock`
  - softs_newenergy：`sugar, cotton, coffee, rubber, fertilizers, lithium_cobalt, rare_earth`
  - freight：`capacity, rates, port_congestion, canal_blockage, strikes, bunker_fuel, sanctions_shipping`
  - fx：`intervention, devaluation, rate_differential, capital_controls`
  - macro：`rates_decision, inflation_release, gdp, stimulus, credit, labor_market`
  - trade_policy：`tariffs, sanctions, export_controls, anti_dumping, trade_deal, quotas`
  - geopolitics：`conflict, election, protest, diplomacy, embargo`
- **事件类型**：见 7.2

`events_coded.sector / sub_topic` 由 CAMEO 码、GTA 类型等通过映射表（`taxonomy.yaml` 的 `coded_map` 节）得到。

### 7.4 语言

不预翻译。GLM-5.3-Flash 直接读 ZH / JA / DE / ES 原文；枚举字段输出英文代码，实体名保留原文并附英文。

### 7.5 评估与验收

- 标注集：300 篇文章（EN / ZH / JA / DE / ES 各 60）+ 100 份官方文件；Claude 预标，用户抽审 20%
- 阈值：板块 F1 ≥ 0.85；子主题 F1 ≥ 0.75；事件类型 F1 ≥ 0.70；方向准确率 ≥ 0.80；`policy_stance` 准确率 ≥ 0.80
- 不达标则改词典 / 原型 / 提示词，每轮记录 `prompt_version`，按版本可回滚重跑

细抽取不产生 API 账单：GLM-5.3-Flash 走 Coding Plan 的积分额度（5 小时窗口 + 周上限）。每篇约 0.9k 输入 + 0.15k 输出 token，30 万篇回填合计约 2.9 亿 token；按智谱公布的套餐参考用量，这相当于 Pro 档一周 Flash 额度（约 17–35 亿 token）的 10–15%，或 Lite 档（约 1.5–3 亿 token/周）一周左右的满额。周增量几百篇，占用可忽略。真正的约束是窗口额度：额度用尽时 `fine.run` 自动停下、工单保留，下个窗口续跑。`report` 里的 `fine_prompt_tokens / fine_completion_tokens` 记录实际用量。

## 8. 更新与运行

### 8.1 水位线与增量

`watermarks` 每源一行。`news_db update` 按传输类型取数：

| 传输 | 增量方式 |
|---|---|
| bulk_file / BigQuery | 文件日期或 `SQLDATE > last_published_at` |
| api | `from-date = last_published_at − 2 天`（重叠两天防漏，靠去重） |
| site_archive | 抓列表页，新条目进详情页 |
| ccnews | 每月初拉上月 WARC，按域名过滤 |

所有写入按主键去重，重跑同一区间结果一致。

### 8.2 调度

| 时间 | 任务 |
|---|---|
| 每周日 02:00 | `update --weekly`：api / site_archive / 官方文本；跑抽取；重建 `features_weekly` |
| 每月 1 日 03:00 | `update --monthly`：ccnews 上月、月度 bulk 文件、月度序列；跑抽取；重建 `features_monthly` |

### 8.3 失败处理

单源失败不阻塞其他源；写入 `ingest_runs(status=failed, error)`；连续两次失败在 `report` 中标红。

### 8.4 特征表

`features_weekly.parquet` / `features_monthly.parquet`，长表：`(period_end, sector, sub_topic, actor_country) → 按 event_type / direction 的事件数、平均语调、policy_stance 计数、相关文章数`，再按 `period_end` 左连接同频序列。周为 ISO 周（周一到周日，`period_end` = 周日）；月为自然月（`period_end` = 月末）。提供 `pivot` 辅助函数转宽表。

## 9. 验证

| 类别 | 内容 |
|---|---|
| 解析器 fixture | 每源一个保存的 HTML / JSON / WARC 片段，测试日期、标题、正文可解析 |
| 已知事件命中 | 2008-09-15 雷曼、2011-03-11 东日本地震、2014-11-27 OPEC 不减产、2015-08-11 汇改、2018-03-22 关税、2020-01-20 疫情、2021-03-23 苏伊士、2022-02-24 俄乌：每条在 `events_coded ∪ events_extracted` 中 ±7 天有记录 |
| 连续性 | 每源每月文章数；月环比跌 > 50% 告警；1999 年前后面板空窗显式标注 |
| 点时点 | 抽查 50 条 `published_at ≤ retrieved_at`；官方文件 `actual_date` 与日历一致 |
| 每轮报告 | 去重率、语言分布、相关比例、细抽取待处理/失败数与 token 用量 |

## 10. 分期

| 阶段 | 周 | 内容 | 产出 |
|---|---|---|---|
| 1 骨架 | 1–3 | 包结构、注册表、`store`、水位线；A 层全部数据集；中国 + 美国官方日历；D 层序列；`features` v0（只有 `events_coded` + `series`） | **可开始建模的月度特征表 v0** |
| 2 API 面板 | 3–6 | Guardian / NYT / 人民日报；归一化、规则、embedding、本地粗分类、GLM-5.3-Flash 细抽取；标注集与评估 | 面板事件表 + 评估报告 |
| 3 CC-NEWS + 站内档案 | 6–9 | WARC 流式管线；El País / zeit / Spiegel / Japan Times / Nikkei Asia 等；欧日官方日历 | 完整面板 2016+，欧洲日本 2016 前 |
| 4 可选 | 9+ | Wayback 定向回填（BBC 等选定源）；LME / BDI 历史源补齐 | 补空窗 |

阶段 1 结束即可用结构化事件 + 官方文本 + 序列开始建模。

## 11. 风险与待验证项

| 项 | 处理 |
|---|---|
| GDELT 2.0 行数与 BigQuery 扫描量 | 阶段 1 先抽样一周核实；超出免费额度则分月跑或付 $5/TB |
| LME 历史、BDI 历史免费源不确定 | 阶段 1 内验证；不行用 FRED / DBnomics 替代 |
| NYT Archive API 翻页限制 | 改用 Article Search 按日窗口 + 版面过滤 |
| Guardian 500 次/天 | 回填 2–3 周，与阶段 2 并行 |
| 站点改版 / robots | fixture 测试即时发现；遵守 robots，≤ 2 req/s |
| Coding Plan 额度窗口（5 小时/周上限）与风控 | 工单队列可中断续跑；2 组并行、不做无限重试；只在 Claude Code（官方支持的工具）里消耗额度，不用 key 直连 |
| 版权 | 面板正文只做个人研究，不再分发 |
| Python 3.14 过新 | uv 固定 3.12 |

## 12. 整体验收标准

- 阶段 1：`features_monthly` v0 覆盖 1996–2026 无缺月；8 条已知事件 8/8 命中
- 阶段 2：Guardian 1999+、NYT 1996+、人民日报 1996+ 三家连续；7.5 节评估全部达标
- 阶段 3：面板 2016+ 无异常空月；CC-NEWS 单月处理 < 48 小时
- 增量：周更单次 < 2 小时；月增 < 24 小时（含细抽取 worker）
