# 来源与版本

## 常用声线

默认使用 chaye741 卡通曼波，备用 MRZKY。保留发布者、仓库修订、下载文件、模型与索引规格。实际推理文件的 SHA-256 见 [checksums.json](02_models/checksums.json)。程序从本地加载权重和检索库。

| 作者或发布者 | 文件与来源 | 本地目录 |
|---|---|---|
| chaye741 | [RVC-Voice-Models](https://huggingface.co/chaye741/RVC-Voice-Models/tree/acfd9f836ca1fc862a594bc303cfccee8d565e94) · `weights/卡通-曼波.pth`、`indices/卡通-曼波.index` | `02_models/voices/mambo/chaye741/` |
| MRZKY | [作者署名和使用说明](https://voice-models.com/model/1nCXNyCGe2d) · [Vitz0807/UmaVoice](https://huggingface.co/Vitz0807/UmaVoice/tree/71dcb425a7f46dffc1c227aba170eacdb00d4cc0) · `Matikanetannhauser.zip` 内的 .pth 和 .index | `02_models/voices/mambo/mrzky/` |

MRZKY 要求使用时注明作者。试听为本机非官方 AI 翻唱，未发布。下载校验不代表取得发布、商用或二次分发授权。

## 工具与通用模型

| 项目 | 版本与上游 |
|---|---|
| RVC | [官方推理代码](https://github.com/RVC-Project/Retrieval-based-Voice-Conversion-WebUI/tree/81eed5e8f68b6bed1789f682fe78cdd324495afc) ，提交 81eed5e8f68b6bed1789f682fe78cdd324495afc。保留原仓库 LICENSE |
| HuBERT 和 RMVPE | [lj1995/VoiceConversionWebUI](https://huggingface.co/lj1995/VoiceConversionWebUI/tree/e6d0c1a17da07c33557852f9dfa2bd44cc75737d) 的 hubert_base 目录和 rmvpe.pt |
| 分轨 | [Demucs](https://github.com/facebookresearch/demucs) 4.0.1，使用 [HTDemucs 权重](https://dl.fbaipublicfiles.com/demucs/hybrid_transformer/955717e8-8726e21a.th)，已核对官方文件名中的哈希前缀，记录完整本地哈希 |
| 音频编解码 | [GyanD FFmpeg 9.1 essentials](https://github.com/GyanD/codexffmpeg/releases/tag/9.1)，压缩包 SHA-256 为 b9bbbb3acece000cbeec994f856649354e52c773807841e78908374b24d658fd，与发布页提供的摘要相符 |
| CUDA 运行库 | [PyTorch 官方版本表](https://pytorch.org/get-started/previous-versions/) 中的 torch 和 torchaudio 2.7.1+cu128，Windows x64、CPython 3.12。使用南京大学镜像下载，并与 PyTorch 官方软件包索引的 SHA-256 核对 |
| 其他依赖 | [依赖版本清单](requirements.lock) |

本次下载的 [torch](https://download.pytorch.org/whl/cu128/torch/) 安装包校验值为 2bb8c05d48ba815b316879a18195d53a6472a03e297d971e916753f8e1053d30。[torchaudio](https://download.pytorch.org/whl/cu128/torchaudio/) 安装包校验值为 4586e3106701b06a4f9377f5c1da9e1d8555e16bd58fd7d810aa3f6cf50bd713。

校验值用于识别版本和传输损坏，无法证明授权情况或模型听感。加载时启用 PyTorch 的 weights_only 模式。Demucs 仅对所需的类和数值类型做局部放行。

## 恢复运行环境

从 Git 克隆后，按上表准备下列本地依赖。已有工作室无需重复安装。

- 将 [固定版本](08_tools/rvc-revision.txt) 的 RVC 上游项目放在 `08_tools/rvc`，保留其许可证。确认 `08_tools/rvc/infer` 目录存在。
- 将 FFmpeg 和 FFprobe 放在 `08_tools/ffmpeg/bin`。伴奏移调需要带有 rubberband 滤镜的构建。
- 以 `02_models` 为根目录，按照 [校验清单](02_models/checksums.json) 中的相对路径放置 HTDemucs、HuBERT、RMVPE 和两套声线文件。各声线目录中的权重和索引分别命名为 `model.pth` 和 `model.index`。完整自检会核对两套声线。
- 安装 uv 并在项目根目录用 PowerShell 创建 Python 3.12 环境。已有环境请跳过第一行。

~~~powershell
uv venv --python 3.12 .\08_tools\environments\studio
$py = ".\08_tools\environments\studio\Scripts\python.exe"
uv pip install --python $py --index-url https://download.pytorch.org/whl/cu128 "torch==2.7.1+cu128" "torchaudio==2.7.1+cu128"
uv pip install --python $py -r requirements.lock
uv pip check --python $py
~~~
