#!/usr/bin/env python3
"""Zero-dependency CLI demo (NumPy + stdlib only) for:
  - tts999_v3.py     (993 B zero-NN pure-physics Mandarin TTS, 16 kHz)
  - picotts10k_zh.py (10,124 B standalone micro-ConvNeXt Mandarin TTS, 24 kHz)
  - bonus/tts999_ja.py (989 B zero-NN pure-physics Japanese TTS, 16 kHz)

Examples:
  python3 demo.py --engine 993b "qing3 wen4 tu2 shu1 guan3 zen3 me5 zou3 ?" -o out_993b.wav
  python3 demo.py --engine 10k  "qing3 wen4 tu2 shu1 guan3 zen3 me5 zou3 ?" -o out_10k.wav
  python3 demo.py --engine ja   "konnichiwa , kyou wa ii tenki desu ne ." -o out_ja.wav
"""
from __future__ import annotations

import argparse
import pathlib
import re
import sys
import wave
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent

INITIALS = (
    "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x",
    "zh", "ch", "sh", "r", "z", "c", "s",
)
FINALS = (
    "a", "ai", "an", "ang", "ao",
    "e", "ei", "en", "eng", "er",
    "i", "ia", "ian", "iang", "iao", "ie", "ii", "iii", "in", "ing", "io", "iong", "iou",
    "o", "ong", "ou",
    "u", "ua", "uai", "uan", "uang", "uei", "uen", "ueng", "uo",
    "v", "van", "ve", "vn",
)
PUNCT_TO_ID = {" ": 1, "!": 2, '"': 3, ",": 4, ".": 5, ":": 6, ";": 7, "?": 8}
INIT_TO_ID = {s: 9 + i for i, s in enumerate(INITIALS)}
FINAL_TO_ID = {
    f"{fin}{t}": 9 + len(INITIALS) + fi * 5 + ti
    for fi, fin in enumerate(FINALS)
    for ti, t in enumerate("12345")
}
ZH_PUNCT_MAP = str.maketrans({"，": " , ", "。": " . ", "！": " ! ", "？": " ? ", "：": " : ", "；": " ; ", "、": " , "})


def split_mandarin_syllable(tok: str) -> tuple[str, str, str]:
    """Normalize either standard pinyin ('qing3', 'yuan2', 'shi4', 'gui4')
    or hyphenated anytts-zh pinyin ('q-ing3', 'sh-iii4') into (initial, final, tone)."""
    t = tok.strip().lower().replace("ü", "v").replace("u:", "v")
    if "-" in t:
        init, rest = t.split("-", 1)
        tone = rest[-1] if rest and rest[-1] in "12345" else "5"
        fin = rest[:-1] if rest and rest[-1] in "12345" else rest
        return init, fin, tone

    tone = t[-1] if t and t[-1] in "12345" else "5"
    body = t[:-1] if t and t[-1] in "12345" else t

    # Zero-initial y / w orthographic rules
    if body.startswith("y"):
        rem = body[1:]
        if rem in ("i", "in", "ing"):
            return "", rem, tone
        if rem in ("u", "ue", "uan", "un"):
            return "", {"u": "v", "ue": "ve", "uan": "van", "un": "vn"}[rem], tone
        if rem == "ou":
            return "", "iou", tone
        return "", "i" + rem, tone
    if body.startswith("w"):
        rem = body[1:]
        if rem == "u":
            return "", "u", tone
        if rem == "ei":
            return "", "uei", tone
        if rem == "en":
            return "", "uen", tone
        if rem == "eng":
            return "", "ueng", tone
        return "", "u" + rem, tone

    init = ""
    for cand in ("zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
                 "g", "k", "h", "j", "q", "x", "r", "z", "c", "s"):
        if body.startswith(cand):
            init = cand
            body = body[len(cand):]
            break

    # Medial / apical / palatal normalization
    if init in ("j", "q", "x") and body.startswith("u"):
        body = "v" + body[1:]
    if body == "i" and init in ("z", "c", "s"):
        body = "ii"
    elif body == "i" and init in ("zh", "ch", "sh", "r"):
        body = "iii"
    elif body == "iu":
        body = "iou"
    elif body == "ui":
        body = "uei"
    elif body == "un":
        body = "vn" if init in ("j", "q", "x") else "uen"
    elif body == "ue":
        body = "ve"
    elif body == "uan" and init in ("j", "q", "x"):
        body = "van"
    return init, body, tone


def tokenize_pinyin(text: str) -> list[str]:
    text = text.translate(ZH_PUNCT_MAP)
    text = re.sub(r"([,\.!?;:])", r" \1 ", text)
    return [tok for tok in text.split() if tok]


def pinyin_to_993b_str(text: str) -> str:
    """Convert standard or hyphenated pinyin into the space-separated format for tts999_v3.say()."""
    out = []
    for tok in tokenize_pinyin(text):
        if tok in PUNCT_TO_ID:
            out.append(tok)
            continue
        init, fin, tone = split_mandarin_syllable(tok)
        out.append(f"{init}-{fin}{tone}" if init else f"{fin}{tone}")
    return " ".join(out)


def pinyin_to_10k_ids(text: str) -> list[int]:
    """Convert standard or hyphenated pinyin into anytts-zh vocab_zh token IDs for picotts10k_zh.S()."""
    ids = [0]
    for tok in tokenize_pinyin(text):
        if tok in PUNCT_TO_ID:
            ids.append(PUNCT_TO_ID[tok])
            continue
        init, fin, tone = split_mandarin_syllable(tok)
        if init:
            if init not in INIT_TO_ID:
                raise ValueError(f"Unknown Mandarin initial '{init}' in token '{tok}'")
            ids.append(INIT_TO_ID[init])
        key = f"{fin}{tone}"
        if key not in FINAL_TO_ID:
            raise ValueError(f"Unknown Mandarin final+tone '{key}' in token '{tok}'")
        ids.append(FINAL_TO_ID[key])
    ids.append(0)
    return ids


def save_wav(path: pathlib.Path, audio: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    x = np.clip(np.asarray(audio, dtype=np.float32), -1.0, 1.0)
    pcm = np.round(x * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser(description="Synthesize speech with 993 B (zero-NN) or 10 KB (micro-NN) TTS.")
    ap.add_argument("text", help="Toned Mandarin pinyin (e.g. 'ni3 hao3 shi4 jie4') or Japanese Romaji (for --engine ja)")
    ap.add_argument("--engine", choices=("993b", "10k", "ja"), default="993b")
    ap.add_argument("-o", "--out", default=None, help="Output WAV path (default: out_<engine>.wav)")
    args = ap.parse_args()

    out_path = pathlib.Path(args.out or f"out_{args.engine}.wav")
    sys.path.insert(0, str(ROOT))

    if args.engine == "993b":
        import tts999_v3
        norm = pinyin_to_993b_str(args.text)
        wav = tts999_v3.say(norm)
        sr = 16000
    elif args.engine == "10k":
        import picotts10k_zh
        ids = pinyin_to_10k_ids(args.text)
        wav = picotts10k_zh.S(ids)
        sr = 24000
    else:
        sys.path.insert(0, str(ROOT / "bonus"))
        import tts999_ja
        wav = tts999_ja.say(args.text)
        sr = 16000

    save_wav(out_path, wav, sr)
    print(f"[{args.engine}] synthesized {len(wav)/sr:.2f}s ({sr} Hz) -> {out_path}")


if __name__ == "__main__":
    main()
