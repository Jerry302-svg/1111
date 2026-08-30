# Douyin Style Profiler

对标账号风格分析工具。输入抖音博主主页分享链接，均衡采集爆款、近期和典型视频，下载并转写音频，再生成带证据来源和质量提醒的结构化风格档案。

这个项目默认面向会配置 Python 环境的 GitHub 用户。推荐使用 Python 3.10+，优先 Python 3.10 / 3.11 / 3.12。项目不内置 Python、浏览器运行时或虚拟环境；所有依赖都写在 `requirements.txt` 里。

## 能做什么

- 用 Playwright 打开抖音并保存登录 Cookie。
- 内置抖音下载层：`DouyinAPIClient + X-Bogus + Top10 + 视频下载 + ffmpeg 抽音频`。
- 用 FunASR 自动转写音频，并做本地标点恢复和繁体转简体。
- 根据转写稿生成 10 个风格模块。
- 自动给分析样本打质量分，优先使用完整转写、文本更充分、互动信号更强的样本。
- 区分完整转写、混合证据和仅标题/描述三种分析模式，证据不足时自动降级。
- 先逐样本提取可逐字核对的证据，再聚合账号稳定模式；稀疏 JSON 会修复并重新校验。
- 每完成一条转写就写入原子检查点，并用参数指纹阻止跨账号错误续跑。
- 内置离线质量门禁，便于在更换模型或提示词后做回归测试。
- 每次分析自动输出质量门禁结果；逐字证据首次不合格时会用更严格约束重试一次。
- 质量不合格时直接列出失败检查和修复动作，完整流程会校验最终报告文件哈希。
- 输出：
  - `profile_videos.json`
  - `transcripts.json`
  - `run_manifest.json`
  - `style_profile.json`
  - `style_report.md`
  - `style_prompt.txt`
  - `style_quality.json`

## 10 个风格模块

1. 开头钩子
2. 内容结构
3. 表达方式
4. 互动引导
5. 选题方式
6. 整体语气
7. 情绪曲线
8. 用户心理
9. 标志性表达
10. 生成建议

## 环境要求

- Python 3.10+，推荐 Python 3.10 / 3.11 / 3.12
- ffmpeg
- 能正常访问抖音网页
- FunASR 转写模型和 CT-Transformer 标点模型，默认使用 ModelScope 本地缓存

ffmpeg 需要能在命令行里直接执行：

```bash
ffmpeg -version
```

## 安装

```bash
git clone <your-repo-url>
cd douyin-style-profiler
pip install -e .
python -m playwright install chromium
cp .env.example .env
```

只分析现成 JSON 时，上面的轻量安装就够了。需要下载后自动转写，再安装 ASR 扩展：

```bash
pip install -e ".[asr]"
```

`requirements.txt` 仍保留为一次性安装全部运行依赖的兼容方式。

```bash
pip install -r requirements.txt
```

如果你不想安装成可编辑包，也可以直接用：

```bash
PYTHONPATH=src python -m douyin_style_profiler --help
```

查看当前工具版本：

```bash
python -m douyin_style_profiler --version
```

## 配置 LLM

LLM 的模型和 API key 由使用者自己提供，项目不内置任何 key，也不绑定某一个平台。

`.env` 中填写：

```text
LLM_PROVIDER=
LLM_MODEL=
LLM_API_KEY=
LLM_BASE_URL=
```

支持的 `LLM_PROVIDER`：

| Provider | 说明 |
| --- | --- |
| `openai` | OpenAI 官方 API |
| `deepseek` | DeepSeek |
| `qwen` | 通义千问 DashScope OpenAI-compatible 模式 |
| `kimi` / `moonshot` | Moonshot / Kimi |
| `zhipu` | 智谱 BigModel |
| `minimax` | MiniMax 全球端点 `https://api.minimax.io` |
| `minimax-cn` | MiniMax 国内端点 `https://api.minimaxi.com`，适合国内区订阅 Key |
| `anthropic` | Claude Messages API |
| `gemini` | Gemini GenerateContent API |
| `openai-compatible` | 任意兼容 `/v1/chat/completions` 的平台或私有网关 |

示例：

```text
LLM_PROVIDER=deepseek
LLM_MODEL=deepseek-chat
LLM_API_KEY=你的key
```

MiniMax 国内区订阅 Key 建议这样填：

```text
LLM_PROVIDER=minimax-cn
LLM_MODEL=MiniMax-M3
LLM_API_KEY=你的订阅key
```

自定义 OpenAI-compatible 网关：

```text
LLM_PROVIDER=openai-compatible
LLM_MODEL=你的模型名
LLM_API_KEY=你的key
LLM_BASE_URL=https://api.example.com
```

如果不传 `--llm`，工具会使用 deterministic fallback 生成基础风格档案，方便先测试流程。

## 转写后处理

视频转写完成后会统一经过三步处理：

1. 去掉 FunASR 逐字输出里的空格。
2. 使用本地 CT-Transformer 标点模型恢复中文标点。
3. 使用 OpenCC 做繁体转简体。

标点模型会先搜索用户环境里已有的 ModelScope 缓存，常见位置包括：

```text
~/.cache/modelscope/hub/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large
%USERPROFILE%\.cache\modelscope\hub\models\iic\punc_ct-transformer_cn-en-common-vocab471067-large
/mnt/c/Users/<你的Windows用户名>/.cache/modelscope/hub/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large
models/modelscope/hub/models/iic/punc_ct-transformer_cn-en-common-vocab471067-large
```

如果你的模型放在其他位置，可以设置：

```bash
export FUNASR_PUNC_MODEL_DIR=/path/to/punc_ct-transformer_cn-en-common-vocab471067-large
```

## 使用

第一步，保存抖音 Cookie：

```bash
python -m douyin_style_profiler login
```

第二步，跑完整流程：

```bash
python -m douyin_style_profiler run --profile-url "https://v.douyin.com/xxxx/" --top-n 10 --llm
```

这个命令会执行：

```text
主页链接 -> Top10 视频采集 -> 视频下载 -> 音频抽取 -> FunASR 转写 -> 风格分析 -> 输出报告
```

默认 `--sample-strategy balanced` 会同时选择高互动、近期和典型样本。需要只研究爆款或近期内容时，可改成：

```bash
python -m douyin_style_profiler run --profile-url "https://v.douyin.com/xxxx/" --sample-strategy engagement --llm
python -m douyin_style_profiler run --profile-url "https://v.douyin.com/xxxx/" --sample-strategy recent --llm
```

如果只想排查下载层：

```bash
python -m douyin_style_profiler download --profile-url "https://v.douyin.com/xxxx/" --top-n 10 --keep-video
```

如果已经下载好了音频，只跑转写：

```bash
python -m douyin_style_profiler transcribe --input outputs/profile_media/profile_videos.json --output outputs/profile_media/transcripts.json
```

如果已经有转写稿，只做风格分析：

```bash
python -m douyin_style_profiler analyze --input examples/transcripts.json --nickname "示例账号" --llm
```

也可以不改 `.env`，直接在命令行指定 LLM：

```bash
python -m douyin_style_profiler analyze \
  --input examples/transcripts.json \
  --nickname "示例账号" \
  --llm \
  --llm-provider deepseek \
  --llm-model deepseek-chat \
  --llm-api-key "你的key"
```

如果只想采集主页卡片文本，不下载视频、不转写：

```bash
python -m douyin_style_profiler run --profile-url "https://v.douyin.com/xxxx/" --metadata-only
```

如果上一次已经生成了 `profile_videos.json` 或 `transcripts.json`，可以断点续跑，避免重复采集、下载或转写：

```bash
python -m douyin_style_profiler run \
  --profile-url "https://v.douyin.com/xxxx/" \
  --output-dir outputs/style_profile \
  --resume \
  --llm
```

`--resume` 会优先复用已有成功转写；如果单条视频缺少下载文件或转写失败，工具只补对应条目。下载和转写每完成一条都会更新检查点。工具会按采集、下载、转写和分析阶段分别计算参数指纹，并核对产物哈希；账号、采样策略或文件内容不一致时不会复用旧数据。缺少新版 `run_manifest.json` 的历史输出会安全地重新采集一次。

也可以控制参与分析的样本数量和最短文本长度：

```bash
python -m douyin_style_profiler analyze \
  --input outputs/style_profile/transcripts.json \
  --sample-limit 8 \
  --min-transcript-chars 30 \
  --llm
```

生成的 Markdown 报告会包含“样本明细”，展示每条样本的证据来源、质量分和可信度，方便确认哪些视频或标题真正进入了分析。

报告顶部的“证据质量”会显示转写覆盖率和分析模式。没有成功转写时，工具只分析标题、选题包装和描述中明确出现的信息，不再推断真实口播句长、停顿或情绪曲线。

### 0.6 可执行质量诊断和产物追踪

`style_quality.json` 不再只有通过/失败布尔值，还会输出 `failed_checks` 和中文 `recommendations`。Markdown 报告会在门禁失败时直接列出应补证据、删越界结论或重做模板等动作。

完整流程完成后，`run_manifest.json` 会记录 `style_profile.json`、`style_report.md`、`style_prompt.txt` 和 `style_quality.json` 的内容哈希，并在分析阶段保存质量门禁状态，便于发现报告被覆盖或结果未经复核。

### 0.5 自动质量门禁和证据修复

每次 `analyze` 或 `run` 都会生成 `style_quality.json`，记录必填模块、证据落地率、样本证据覆盖率和高风险生成建议检查。Markdown 报告顶部会直接显示“通过”或“需要复核”，无需再手动判断报告是否可用。

当模型第一次返回的引文无法在原始样本中逐字找到时，工具会用零温度和更严格的引文约束重试一次。重试仍不合格就丢弃该观察，不会把无法核对的内容写进报告。

### 0.4 稳定续跑和分析缓存

启用 LLM 时，逐样本观察和最终综合报告会缓存在输出目录的 `.analysis_cache/` 中。缓存键包含证据内容、提示词版本、服务商和模型，不保存 API Key；相同输入重跑时可直接复用，文本、模型或提示词版本变化后会自动失效。

媒体分析现在分别记录场景检测、静音检测和字幕 OCR 的状态。某个组件报错时会标成 `partial` 或 `failed`，不会再把工具失败误写成“零转场”“零静音”或“零字幕”。报告会给出完整/部分可用的媒体样本数和下一步动作。

### 0.3 证据和报告增强

完整流程会在删除临时视频前提取镜头切换、平均镜头长度、静音比例、分辨率和帧率。如果系统安装了 `tesseract`，还会抽帧估算字幕密度。FunASR 返回时间戳时，报告中的逐字证据会显示类似 `[00:12-00:18]` 的定位。

额外生成可公开分享的脱敏版本：

```bash
python -m douyin_style_profiler run \
  --profile-url "https://v.douyin.com/xxxx/" \
  --redact-export \
  --llm
```

检查一份仿写脚本是否符合结构并避免照抄来源：

```bash
python -m douyin_style_profiler audit-script \
  --profile outputs/style_profile/style_profile.json \
  --script draft.txt \
  --source-transcripts outputs/style_profile/transcripts.json
```

`run_manifest.json` 会记录媒体特征覆盖率、时间戳覆盖率、模型耗时、重试次数、token 用量和请求指纹；请求指纹是哈希值，不保存 API Key 或完整提示词。

## 质量回归

生成报告后，可以运行完全离线的质量检查：

```bash
python -m douyin_style_profiler evaluate --input outputs/style_profile/style_profile.json
```

它会检查必填模块完整率、逐字证据有效率，以及仅标题模式下是否出现了无依据的口播判断；未通过时会返回对应修复建议。发布新版本或更换 LLM 时，建议用同一份脱敏输入连续运行三次；详细标准见 `evals/README.md`。

需要验收整次运行时，使用 manifest 一次检查运行状态、核心产物哈希和质量门禁：

```bash
python -m douyin_style_profiler verify-run \
  --manifest outputs/style_profile/run_manifest.json
```

命令通过时退出码为 0；产物缺失、被覆盖、运行未完成或质量门禁未通过时退出码为 1。它还会核对总参数与各阶段参数指纹、顶层运行参数、视频/转写条目数量，以及 manifest 与质量报告中的门禁状态，避免旧清单和新产物被误当成同一次运行。结果中的 `verified_checks` 会列出已通过的语义检查。只想核对完整性、允许报告进入人工复核时，可增加 `--allow-quality-review`。

所有 JSON、转写、manifest、分析缓存和报告均通过同目录唯一临时文件原子替换。多个写入回调同时完成时不会争用固定 `.tmp` 文件；替换失败会清理临时文件，并保留上一份完整产物。

## 环境自检

如果不确定本机环境是否准备好，可以先运行：

```bash
python -m douyin_style_profiler doctor
```

它会检查 Python 版本、ffmpeg、Cookie 文件、LLM 配置完整性和 FunASR 包是否可导入。只想做主页文本采集或已有转写稿分析时，可以跳过转写依赖检查：

```bash
python -m douyin_style_profiler doctor --skip-transcription
```

## 输出目录

默认输出在 `outputs/`：

```text
outputs/
  profile_videos.json
  transcripts.json
  run_manifest.json
  style_profile.json
  style_report.md
  style_prompt.txt
  style_quality.json
```

FunASR 首次转写前会先搜索用户已有的 ModelScope 缓存，例如 `~/.cache/modelscope/`、`~/.modelscope/`、Windows 原生的 `%USERPROFILE%\.cache\modelscope\`、WSL 里的 `/mnt/c/Users/<用户名>/.cache/modelscope/`，以及项目内 `models/modelscope/`。只有找不到可用模型时，才会下载到项目内 `models/modelscope/`。模型文件不建议提交到 GitHub。

## 项目结构

```text
src/douyin/                  抖音下载 vendor 层
src/douyin_style_profiler/   工具本体
examples/                    示例转写输入
tests/                       单元测试
models/                      本地模型缓存目录
outputs/                     运行输出目录
```

## 测试

```bash
pip install -e ".[dev]"
python -m pytest -q
python -m compileall -q src tests
python -m ruff check src/douyin_style_profiler tests
python -m build
```

这些测试只覆盖本地逻辑、配置解析、报告生成和轻量流程编排，不会真实登录抖音、下载视频、安装浏览器运行时或下载 FunASR 模型。

## 合规说明

本项目只提供个人授权场景下的浏览器自动化、视频下载、音频转写和风格分析能力，不内置任何 Cookie、账号凭证或真实博主数据。使用者需要确保自己对采集、下载、转写和分析的数据拥有合法使用权限。

## 第三方声明

Cookie 获取流程参考了公开项目 `jiji262/douyin-downloader` 的使用体验：通过 Playwright 打开浏览器，用户自行登录后保存 Cookie 到本地配置。

`src/douyin/` 下的部分下载层 vendor 代码包含第三方实现思路或许可证头部。请在使用、修改和分发本项目时保留相关源文件中的版权和许可证声明。
