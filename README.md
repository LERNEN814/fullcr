# FullCR

> **Local-first full-content document reconstruction ("pan-OCR")**: convert smartphone book photos and scanned STEM exams—complete with spine curvature, bleed-through, diagonal gray watermarks, pen scribbles, LaTeX formulas, merged-cell tables, and circuit/physics schematics—into **high-fidelity, selectable pure-vector PDFs** with non-printing QA annotations.

[![CI](https://github.com/LERNEN814/fullcr/actions/workflows/ci.yml/badge.svg)](https://github.com/LERNEN814/fullcr/actions/workflows/ci.yml)
![Python 3.12](https://img.shields.io/badge/python-3.12-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)

---

## 核心特性 / Highlights

- **本地优先 GPU 计算（适配 8 GB 显存）**：Stage 1 (`UVDoc` 曲面展平) 与 Stage 2 (`MinerU 4.x` 隔离进程版面/公式/表格解析) 顺序调度，单阶段显存峰值可控在 `≤ 6.5 GB`。
- **真实书页与扫描试卷全要素清洗**：
  - 斜向/竖直书脊自动追踪裁剪，清除左/右邻页文字且不误伤印刷试卷矩形外框；
  - CIE Lab 纸基相对色度去彩色笔迹（防暖色台灯泛黄误伤），凸曲线光照归一化同时消除纸背透字与浅灰斜向水印，保留极细公式上下标与相量点号（$\dot{U}$、$\dot{I}$）。
- **插图 L2 / L3 分级矢量化**：
  - **L3 语义矢量代码（在线 Flash 模式）**：结合周围正文上下文将电路图、物理示意图、框图等重建为独立矢量 `SVG` 或 `Typst CeTZ`，并经过 `typst compile` + 方向/极性枚举视觉复核闭环，失败自动降级 L2；
  - **L2 洁净矢量/栅格（离线或复杂插画）**：线稿经 2× 超分后由 `VTracer` 转为透明底二值矢量 SVG，实物彩照保留原彩并叠加 PDF 不可见可搜索文字层（`render_mode=3`）。
- **原貌优先 + 双轨非打印 PDF 批注**：
  - Stage 4 对照原图自动修复确凿的纯印刷 OCR 误差并记录于 `audit.json`；
  - 实质性内容风险（黑笔遮挡 `ink_obscured`、公式一致性 `formula_consistency`、疑似勘误 `possible_erratum`、术语引用 `terminology_or_ref`）以右侧琥珀色非打印便利贴注入（`FullCR QA`）；
  - 页边独立手写笔记以蓝色非打印便利贴保留（`Reader Note`）。两类批注均清除 `PDF_ANNOT_IS_PRINT`，打印零污染。
- **Typst 高保真矢量排版**：支持竖版单栏、侧边图文混排（图注强绑定防漂移）、横版 A3/A4 双栏试卷自适应幅面、超宽公式列内自动缩放防重叠、合并单元格表格与 Box-Fit 单页防溢出。
- **内置本地 Web 工作台 (`fullcr ui`)**：浏览器拖拽选择本地图片或 PDF、指定页码范围、实时查看处理进度、左右视觉对照、内置矢量 PDF 预览、审查 QA/修复日志并一键导出 PDF 或完整归档 ZIP。

---

## 流水线架构 / Architecture

```mermaid
flowchart LR
    In["书页照片 / 扫描 PDF"] --> S1["Stage 1<br/>斜向书脊隔离 + UVDoc 展平<br/>去彩笔/背透/灰水印"]
    S1 --> S2["Stage 2<br/>MinerU 4.x 隔离进程<br/>版面/公式/表格/图注解析"]
    S2 --> S3["Stage 3<br/>L3 矢量图代码重建+复核<br/>或 L2 2x VTracer/彩图"]
    S2 --> S4["Stage 4<br/>Flash 内容级 QA<br/>OCR安全补丁 + 双轨批注"]
    S3 --> S5["Stage 5<br/>Typst 矢量排版引擎<br/>图文混排/横版双栏/Box-Fit"]
    S4 --> S5
    S5 --> S6["Stage 6<br/>PyMuPDF 注入非打印批注<br/>+ 左右视觉对照图"]
    S6 --> Out["高保真纯矢量 PDF + audit.json"]
```

---

## 环境要求与安装 / Installation

### 1. 系统依赖
- **Python 3.12** + [`uv`](https://docs.astral.sh/uv/)
- [**Typst CLI**](https://github.com/typst/typst)（>= 0.13，Windows 可用 `scoop install typst` 或 `winget install Typst.Typst`；macOS `brew install typst`；Linux 可下载官方 release 二进制）
- （可选）NVIDIA GPU + CUDA 12.8 驱动（无 GPU 时可设置 `FULLCR_DEVICE=cpu`）

### 2. 安装 Python 依赖

```bash
git clone https://github.com/LERNEN814/fullcr.git
cd fullcr

# 完整安装（含 MinerU 4.x 本地解析 + Web UI + 开发测试工具）
uv sync --extra parse --extra dev
```

> **提示**：`pyproject.toml` 中默认配置了南京大学 PyTorch `cu128` 镜像源加速国内下载；海外网络用户可将其替换为 `https://download.pytorch.org/whl/cu128`。

### 3. 本地配置（可选）

```bash
cp .env.example .env
```

按需编辑 `.env`（已被 `.gitignore` 忽略，不会提交到 Git）：

| 环境变量 | 默认值 | 说明 |
|---|---|---|
| `FULLCR_MODEL_CACHE_DIR` | `./.fullcr_models` | UVDoc 与 MinerU 本地权重缓存目录 |
| `FULLCR_DEVICE` | `cuda` | 本地推理设备（`cuda` 或 `cpu`） |
| `FULLCR_MINERU_BACKEND` | `standard` | MinerU 4.x 解析档位（`flash` / `basic` / `standard` / `advanced`） |
| `FULLCR_OFFLINE` | `0` | 设为 `1` 强制纯本地离线模式（零外部 API 调用） |
| `FULLCR_FLASH_BASE_URL` | Google Gemini REST | 支持 Gemini 原生接口或任意 OpenAI 兼容端点（如 `https://api.deepseek.com/v1`） |
| `FULLCR_FLASH_MODEL` | `gemini-2.5-flash` | 多模态校验模型名（如 `deepseek-flash`、`gemini-2.5-flash`） |
| `FULLCR_FLASH_API_KEY` | *(空)* | Flash API 密钥（在线模式必填；也可在 Web UI 会话中临时填写） |

---

## 快速使用 / Quick Start

### 方式一：本地 Web UI 工作台（推荐）

```bash
uv run fullcr ui
```

启动后自动打开 `http://127.0.0.1:8765`：
1. 拖拽或点击选择本地图片（单张或多张）或扫描 PDF；
2. 可选填写页码范围（如 `1-3, 5`）与切换 **纯本地离线 / 在线 Flash 增强**；
3. 点击 **开始矢量重建**，实时查看各阶段进度；
4. 完成后可在界面内切换 **左右视觉对照 / 成品 PDF 预览 / QA 批注与修复审计**，并一键导出矢量 PDF 或完整 `.zip` 归档。

### 方式二：命令行 CLI

```bash
# 1. 纯本地离线模式（零 API 消耗，插图走 2x VTracer 矢量/洁净栅格）
uv run fullcr run book_page.jpg -o out/book_page.pdf --offline

# 2. 在线完整模式（本地 GPU 解析 + Flash L3 矢量图重建 & 内容 QA 批注）
# PowerShell:
$env:FULLCR_FLASH_API_KEY="your-api-key"
$env:FULLCR_FLASH_BASE_URL="https://api.deepseek.com/v1"
$env:FULLCR_FLASH_MODEL="deepseek-flash"
uv run fullcr run book_page.jpg -o out/book_page_vec.pdf

# 3. 批量处理多页扫描 PDF 的指定页码范围，并启用断点缓存复用
uv run fullcr run exam_collection.pdf -o out/exam_p1_3.pdf --pages "1-3, 71" --resume
```

---

## 工作目录产物 / Output Artifacts

每页处理完成后会在 `--workdir`（或输出文件同级目录）生成透明可审计的中间产物：

```text
work/page_001/
├── dewarped_orig.png      # 全彩展平参考图（保留原图与笔迹）
├── clean_page.png         # 去彩笔/去背透/去灰水印高对比洁净图
├── page_ir.json           # Stage 2 MinerU 归一化版面 IR
├── patched_ir.json        # Stage 4 应用安全 OCR 补丁后的 IR
├── audit.json             # 每一条 OCR 自动修复补丁的证据与状态日志
├── qa_annotations.json    # 非打印内容批注与手写笔记 JSON
├── figures/               # L3 SVG/CeTZ 与 L2 矢量/栅格插图及预览
├── page.typ               # 可直接二次编辑的 Typst 矢量源码
├── final.pdf              # 单页含非打印批注的纯矢量 PDF
└── diff_preview.png       # 左右原图 vs 矢量重建视觉对照图
```

---

## 开发与测试 / Development & Testing

```bash
# 运行完整单元测试与集成测试（无需 GPU 或 API Key）
uv run pytest -m "not e2e" -q -W error::pytest.PytestUnhandledThreadExceptionWarning

# 运行真实本地 GPU E2E 验收（需已安装 [parse] 并提供本地样例）
FULLCR_OFFLINE=1 uv run pytest tests/test_e2e_page233.py -m e2e -v -s
```

---

## License

[MIT](LICENSE)
