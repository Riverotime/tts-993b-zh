# tts-993b-zh — 993-Byte Zero-NN & 10 KB Micro-NN Mandarin TTS

**Mandarin Chinese Text-to-Speech pushed across the 1 KB physical boundary:**
- **[`tts999_v3.py`](./tts999_v3.py) — `993 bytes` (10 lines of pure NumPy, ZERO neural network, ZERO `zlib`, ZERO external weights)**: 78-byte ASCII articulatory/tone table + minimum-phase harmonic vocal tract + quadratic all-pass glottal phase dispersion (`-.2j*u`), evolved via **Heuristic Learning (HL)** on a 22-sentence dev set only. Achieves **17.46% CER** (`17.70% ± 0.20%` across 3 seeds, `15.08%` on daily utterances) on a sealed 22-sentence blind test at **88.6× real-time** on CPU.
- **[`picotts10k_zh.py`](./picotts10k_zh.py) — `10,124 bytes` (`9.89 KiB` standalone Python + NumPy micro-neural file)**: Factorized Mandarin embedding `emb(75, 8)` + 21.7K micro-ConvNeXt + rate-distortion QAT + single-big-int rANS (`8,348 B` weights + `1,776 B` code) + 600 B 24 kHz minimum-phase vocoder distilled from `351 KB` [`anytts-zh`](https://github.com/rgrluo/anytts-zh) (**35× smaller**). Achieves **3.59% CER** (`3.17%` daily) on the exact same sealed blind test at **10.2× real-time**.
- **[`bonus/tts999_ja.py`](./bonus/tts999_ja.py) — `989 bytes` (Bonus Japanese Zero-NN TTS)**: 13-line pure-NumPy Japanese synthesizer (`16.46% ± 1.37%` sealed reading CER across 15 unseen sentences).

> **Why this became possible — Credit to Jiayi Weng ([`@trinkle23897`](https://x.com/trinkle23897))**
>
> TTS models have been shrinking rapidly: `<50 MB` NeuTTS Mini-1 (`@neuphonicspeech`) → `<10 MB` `mili-tts` (`@kevinzhow`) → `254 KB` `kanti-tts` → `351 KB` Mandarin [`anytts-zh`](https://github.com/rgrluo/anytts-zh) → `10 KB` English [`pico-tts-687`](https://github.com/byin-cwi/pico-tts-687).
>
> Below **1 KB total (code + data)**, neural weight compression hits a hard wall: the rANS decoder, forward pass, and vocoder code alone eat ~650–700 B before a single weight is stored. Inspired directly by **Jiayi Weng (`@trinkle23897`)**'s **Heuristic Learning (HL)** / *"Beating Neural Nets with Code"* paradigm, we dropped neural networks entirely under 1 KB and let a coding agent iteratively evolve pure acoustic physics code against an objective eval loop — and then mapped the exact threshold (`10 KB`) where micro-neural weights take over naturalness.

---

## The Entire 993-Byte Mandarin TTS (`tts999_v3.py`)

Only dependency: `numpy`. Zero weight files, zero `zlib`, zero `exec`.

```python
from numpy import*
def say(s):
 B=array([*b"OZHPI^HhBqDLBgEZCcI]4a5R9><BH546/GNE_dXPJCcXXOrof`b|ndfT`nKprob^f|[LZZ]Pc]JEce"]).reshape(-1,2)/20-3;F=[]
 for x in"-: zh:Z ch:C sh:S ng:N iii:R ii:I ie:iE ei:Ei ian:iEn".split():s=s.replace(*x.split(":"))
 for w in f". {s} .".split():
  if w<"@":F+=[[1,0]*3]*9;continue
  t="1234".find(w[-1]);k="bdgptkjZzqCcfxSsh_lrmn".find(w[0]);w=w[k>=0:-1];d,o=B[t+13];m=18-7*(t<0)
  if~k:l,q=B[k+17];F+=[[.3-k//20*.6,0,q,k//18*.5,l,o]]*[4,3,0,6][k//6]+[[.3,.05,q,0,l,o]]*int("19699900"[k//3])
  for j in range(m):u,v=B["aoeEiuvIRrnN".find(w[j*len(w)//m])];F+=[[u,.012,2,1-.3*j/m,v,o+d*j/m]]
 N=len(F);F=array(F).T;F[3:,1:-1]=(F[3:,:-2]+F[3:,1:-1]+F[3:,2:])/3;a,n,c,g,b,p=[interp(r_[:N-1:.008],r_[:N],x)for x in F];s=.26*2**p;k=c_[1:24];f=k*s;u=f*f;t=.05j*(f+u)-u;v=f/(u+.15)**.9/(a*a+t)/(b*b+t)/(8+t)/(13+t)/(1+(a<0)*2*u);Q=cumsum;y=g/abs(v).sum(0)*(v*exp(1j*k*Q(.4*s)-.2j*u)).real.sum(0)+n*convolve(random.randn(len(a)-6),[1]*7)*cos(Q(.8*c));return y/std(y)/7
```

---

## Quick Start (5 Seconds, NumPy Only)

```bash
pip install numpy

# 1) 993-byte Zero-NN Mandarin TTS (16 kHz)
python3 demo.py --engine 993b "qing3 wen4 tu2 shu1 guan3 zen3 me5 zou3 ? cong2 zhe4 li3 zhi2 zou3 jiu4 dao4 le5 ." -o out_993b.wav

# 2) 10 KB Standalone Micro-NN Mandarin TTS (24 kHz)
python3 demo.py --engine 10k  "qing3 wen4 tu2 shu1 guan3 zen3 me5 zou3 ? cong2 zhe4 li3 zhi2 zou3 jiu4 dao4 le5 ." -o out_10k.wav

# 3) Bonus: 989-byte Zero-NN Japanese TTS (16 kHz, Romaji input)
python3 demo.py --engine ja   "konnichiwa , kyou wa ii tenki desu ne ." -o out_ja.wav
```

Or call `tts999_v3.py` directly in Python:

```python
import wave, numpy as np
from tts999_v3 import say

wav = np.clip(say("ni3 hao3 shi4 jie4"), -1, 1)
with wave.open("hello.wav", "wb") as f:
    f.setparams((1, 2, 16000, 0, "NONE", ""))
    f.writeframes((wav * 32767).astype("<i2").tobytes())
```

You can also open [`index.html`](./index.html) locally to listen to side-by-side blind-test samples (`samples/993b/` vs `samples/10k/`).

---

## Sealed Blind-Test Benchmark (N = 22 Unseen Sentences)

All models were evaluated on the exact same **sealed 22-sentence Mandarin test split** (never seen during HL search or distillation) using SenseVoice ASR for Character Error Rate (CER):

| Model | Total Size | Paradigm | Sealed Blind CER ↓ | Daily Split CER ↓ | MelDTW ↓ | HNR ↑ | Speed (CPU) |
|---|---:|---|---:|---:|---:|---:|---:|
| `anytts-zh` (teacher) | 351 KB* | C99 neural + 87 KB Hanzi G2P | **1.67%** | 2.38% | 0.000 (ref) | 0.794 | — |
| **`picotts10k_zh.py`** | **10,124 B (9.89 KiB)** | Micro-ConvNeXt + rANS + 600 B vocoder | **3.59%** | **3.17%** | **0.748** | **0.810** | **10.2× RT** |
| **`tts999_v3.py`** | **993 B** | **Zero-NN pure physics + HL (10 lines)** | **17.46%** (`17.70% ± 0.20%` 3-seed) | **15.08%** | **1.432** | **0.767** | **88.6× RT** |
| `bonus/tts999_ja.py` | 989 B | Zero-NN pure physics + HL (Japanese) | 16.46% ± 1.37% (N=15 JA) | — | — | — | ~85× RT |

### Transparent Scope & Honest Caveats

- **Pure acoustic engines (no Hanzi G2P dictionary)**: Both `tts999_v3.py` (`993 B`) and `picotts10k_zh.py` (`10,124 B`) take **toned Mandarin pinyin / phoneme IDs** as input. Unlike `anytts-zh` (`351 KB`), they do **not** bundle an ~87 KB Chinese character-to-pinyin dictionary.
- **Why 993 B sounds robotic while 10 KB sounds natural**: Under 1 KB, zero-NN articulatory physics maximizes intelligibility per byte (clear vowels, 4 Mandarin tones, fricatives/plosives), with an unmistakable droid timbre. Once ~8.3 KB of rANS-compressed micro-neural weights become available at 10 KB, coarticulation and prosody drop blind CER from `17.46%` to `3.59%`.

---

## 中文简介

受 **翁家翌（[`@trinkle23897`](https://x.com/trinkle23897)）** 的 **Heuristic Learning（HL / 用代码替代神经网络）** 启发，本项目实测了中文 TTS 在 **1 KB 物理极限** 两端的边界：

1. **[`tts999_v3.py`](./tts999_v3.py)（`993 字节`，10 行纯 NumPy，零神经网络）**：在 1 KB 以内，神经网络连解码和前向代码都塞不下；彻底抛弃神经网络后，用 78 字节 ASCII 共振峰/声调表 + 最小相位谐波声道 + 全通相位柔化，只在 22 句开发集跑 HL 闭环演化。在 22 句完全未见的封存盲测上达到 **17.46% 字错率**（3 组种子 `17.70% ± 0.20%`），CPU **88.6× 实时**。自带机器人质感，但字字听得清。
2. **[`picotts10k_zh.py`](./picotts10k_zh.py)（`10,124 字节 / 9.89 KiB`，独立微神经单文件）**：从 `351 KB` [`anytts-zh`](https://github.com/rgrluo/anytts-zh) 蒸馏压缩至 **1/35 体积**（声韵母/声调分解嵌入 + 21.7K 微型 ConvNeXt + 率失真 QAT + 单大整数 rANS + 600 B 24 kHz 声码器），同一套盲测字错率降至 **3.59%**（日常句 **3.17%**），机械感彻底消失。
3. **口径说明**：两者均为纯声学引擎（吃带声调拼音/音素输入，不含 87 KB 汉字词典）。安装 `numpy` 后运行 `python3 demo.py` 即可在 5 秒内复现两版音频。

---

## Credits & References

- **Jiayi Weng ([`@trinkle23897`](https://x.com/trinkle23897))** — *Learning Beyond Gradients* & *Beating Neural Nets with Code* (Heuristic Learning paradigm that made `<1 KB` non-neural synthesis possible)
- **[`rgrluo/anytts-zh`](https://github.com/rgrluo/anytts-zh)** — 351 KB C99 Mandarin TTS used as teacher and benchmark reference
- **[`byin-cwi/pico-tts-687`](https://github.com/byin-cwi/pico-tts-687)** — `picotts10k.py` single-big-int rANS + micro-ConvNeXt paradigm adapted for Mandarin in `picotts10k_zh.py`
- **`@neuphonicspeech` (NeuTTS Mini-1)**, **`@kevinzhow` (`mili-tts`)**, **`kanti-tts`** — community inspiration pushing tiny edge TTS forward

## License

- **Code (`tts999_v3.py`, `bonus/tts999_ja.py`, `demo.py`, `index.html`)**: [Apache-2.0](./LICENSE)
- **Embedded weights inside `picotts10k_zh.py`**: Distilled from `rgrluo/anytts-zh` (pretrained on BZNSYP); consistent with upstream `anytts-zh`, provided for **non-commercial research and educational use only**.
