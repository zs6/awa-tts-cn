# awa-tts 中文改造（路线 B · 探针版）

把 [sizumita/awa-tts](https://github.com/sizumita/awa-tts)（2 KB 日语 TTS）改造成说中文的工程代码。
上游只提供日语：56 个日语音素、假名硬编码、4 档 pitch accent。本仓库是中文 fork 的脚本部分（**不含数据与模型**）。

## 改了什么

| 模块 | 改动 |
|---|---|
| `cn_frontend.py` | 中文前端：文本 → 38 符号音素表 `zh-l1-1`（8 控制 + 21 声母 + 8 韵母原子 `a o e i u v ii iii` + 韵尾 `ng`）；声调 1–5 写入 `pit`；pypinyin TONE3 + 一/不/3+3 变调 + 数字归一化；y/w 折入韵母、j/q/x 后 u→v、儿化/er 处理 |
| `common.py` | 训练公共库中文化：38 音素表、38×24 中文调音特征矩阵、16 维中文韵律特征（声调 one-hot、韵腹、音节/短语/句位置等）、由音素序列反推音节的解析器、中文时长先验 |
| `train_voice.py` | 新增 `cn_probe` / `cn_probe_s` 架构；`--fp32-only`（跳过量化与蒸馏）、`--save-pt`（保存 FP32 EMA 权重）、`--no-amp`（T4 用纯 FP32）、`--monitor-samples/--monitor-every`（训练中合成监听 WAV） |
| `build_cache.py` | 从 Baker (BZNSYP) 构建声学缓存：解析 Praat TextGrid（声母/带调韵母/sil 边界，免 MFA 对齐）→ 24 kHz 重采样 → WORLD harvest F0 + d4c 非周期度 → numpy STFT → 谐波/噪声拆分 → 64/32 点 mel 采样 → `acoustic_cache.pt` |
| `say_cn.py` | 文本 → WAV 的 Python 参考推理（`--weights` 用 FP32 权重，`--model` 用量化 `.k2fn`） |
| `verify_cache.py` | 缓存完整性校验与子集切片 |

## 缓存格式（`acoustic_cache.pt`）

| 键 | 类型/形状 | 含义 |
|---|---|---|
| `ids` | int16 [N_phon] | 音素 ID（0–37） |
| `pit` | int8 [N_phon] | 声调 1–5（停顿 0） |
| `d` | int16 [N_phon] | 每音素帧数（hop 256 @ 24 kHz） |
| `raw` | f32 [N_phon, 2] | `[log1p(d), 1.0]` |
| `p_off` / `f_off` | int64 [U+1] | 每句在音素/帧维度的起止 |
| `f0` | f32 [N_frame] | `log(F0/200)` |
| `sh` / `sn` | f16 [N_frame, 64/32] | 谐波 / 噪声对数幅度谱（0–12 kHz mel 采样） |

全量 Baker（9999 句、449,957 音素、3,410,664 帧、10.11 h）缓存 643 MB；由 `build_cache.py` 生成（需自行下载 Baker 数据集）。

## 在 Colab 上训练

打开 [`awa_cn_train_colab.ipynb`](awa_cn_train_colab.ipynb)（也可直接访问
`https://colab.research.google.com/github/zs6/awa-tts-cn/blob/main/awa_cn_train_colab.ipynb`），
按提示手动上传 `acoustic_cache.pt` 后依次运行即可。

## 许可

- 代码继承上游 [Apache License 2.0](https://github.com/sizumita/awa-tts/blob/main/LICENSE)。
- 训练数据 Baker（BZNSYP）**仅限非商用**；由其提取的缓存与训练出的模型同样受此限制。
