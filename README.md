# 曼波翻唱工作室

把音频和可选的同名 LRC 放进 `00_inbox`，告诉 Codex 要翻唱哪几首即可。默认用 **卡通曼波 chaye741**，MRZKY 仅作备用。程序在本机生成完整的 24 位 FLAC 和 320 kbps MP3，分别保存在 `05_output/FLAC` 和 `05_output/MP3`。

## 首次安装

仓库包含工作室代码、预设、依赖清单、测试和模型校验值。模型、第三方运行环境、曲库、分轨、工程及成品均保存在本机。换电脑时如需继续精修已有歌曲，请另外迁移曲库、数据库及相关工程和音频。

1. 在配有 NVIDIA 显卡的 Windows 电脑上，按 [环境与模型说明](SOURCES.md#恢复运行环境) 准备 Python、RVC、FFmpeg 和模型文件。
2. 运行 `.\start.bat check` 核对依赖、GPU 和校验值。首次运行会创建本地工作目录。
3. 运行 `.\start.bat test` 在临时曲库中验证合成音的分轨、换声、精修和导出。

## 日常操作

在项目根目录用 PowerShell 运行。双击 `start.bat` 选 1 可以自行批量翻唱，直接导出自动版。由 Codex 代做时先听草稿，按需精修后再发布。所有处理都在本机完成。

~~~powershell
.\start.bat import
.\start.bat list
.\start.bat cover --id S000001 --draft
~~~

- 仅扫描投放区顶层，按 SHA-256 去重。原件保存在 `01_library`，分轨在 `03_stems`。旧歌直接按编号处理。
- `list` 从 `database.sqlite` 列出当前成品版本。工程目录里的最大编号可能只是试音草稿。项目级搜索会按 `.ignore` 跳过工程、归档和环境等目录，按编号直接打开目标文件即可。
- 自动流程采用 HTDemucs 分轨、RMVPE 测音高、RVC 换声。可用 `--key` 调伴奏、`--vocal-shift` 调人声或用 `--original-key` 保持原调，三选一。需要时调 `--style ballad|balanced|fast`、`--index-rate` 和 `--vocal-db`。
- 工程在 `04_projects/mambo/歌曲编号/版本/`。试听 `mix.wav`，必要时对照 `converted.wav` 和分轨中的 `vocals.wav`。新草稿自动生成 `review.json`，早期工程可运行 `review` 检查。

## 局部精修

以当前歌曲编号和版本为准。示例的时间单位是秒，精度 10 ms。第一条复查已完成的修复，第二条演示怎样从原版生成新草稿。

~~~powershell
.\start.bat review --id S000001 --version v011 --compare v009 --start 195 --end 197
.\start.bat refine --id S000001 --version v009 --start 195.07 --end 196.60 --mode retake --reference 55.43 --reference-shift 1 --fade-ms 53 --smooth-ms 9
~~~

| 模式 | 用途 |
|---|---|
| `render` | 用本段原人声重新换声。可借用参考段的连续音高，保留本段发音 |
| `retake` | 用同曲另一遍清楚的原人声重新换声，适合咬字被和声盖住的句子 |
| `copy` | 借用同一版已经换好的重复句，要求歌词、节奏和调性一致 |

`--reference` 指定等长参考段的起点。`retake` 和 `copy` 必填。前两种模式允许给参考旋律升降最多 5 个半音，也可用 `--smooth-ms` 轻微平滑音高，默认 0，最高 60。两端淡化 `--fade-ms` 默认各 80 ms。保留目标段伴奏，重唱会替换选段内的叠加人声。

程序核对选段外的无损采样。复听前后衔接，确认改善再用 `.\start.bat publish --id 歌曲编号 --version 草稿版本` 导出。旧成品按歌曲和版本保存在 `99_archive/versions`。日常无需打开归档。

## 维护

Windows 11、Python 3.12、NVIDIA CUDA。一次运行一个工作室任务。模型、许可和工具见 [SOURCES.md](SOURCES.md)，依赖见 [requirements.lock](requirements.lock)。合成音自检使用临时曲库，报告在 `11_reports`，错误日志在 `10_logs`。

~~~powershell
.\start.bat check
.\start.bat test
.\08_tools\environments\studio\Scripts\python.exe -m unittest discover -s tests -v
~~~

## 贡献者

[AlfieFreeze](https://github.com/AlfieFreeze) 负责项目需求、试听评估与版本取舍。[OpenAI Codex](https://github.com/codex) 协助开发工作室、编写测试和调试音频流程。
