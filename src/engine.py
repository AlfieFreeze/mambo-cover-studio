"""Local inference and audio I/O. Paths are independent of the shell's cwd."""
from __future__ import annotations

from contextlib import chdir
import hashlib
import json
import os
import subprocess
import sys
import warnings
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TOOLS = ROOT / "08_tools"
MODELS = ROOT / "02_models"
CACHE = ROOT / "09_cache"
BIN = TOOLS / "ffmpeg/bin"
RVC = TOOLS / "rvc"
os.environ.update(
    PATH=str(BIN) + os.pathsep + os.environ.get("PATH", ""),
    PYTHONUTF8="1", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1",
    HF_HOME=str(CACHE / "hf"), TORCH_HOME=str(CACHE / "torch"),
    NUMBA_CACHE_DIR=str(CACHE / "numba"), RVC_CUDA_GRAPH="0",
    OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="1",
    TORCH_FORCE_WEIGHTS_ONLY_LOAD="1",
)
import numpy as np
import soundfile as sf

SUMS = json.loads((MODELS / "checksums.json").read_text("utf-8"))
DEMUCS = "separation/955717e8-8726e21a.th"
RATE = 44100


def sha(path: Path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def checked(key: str):
    path = MODELS / key
    if sha(path) != SUMS[key]:
        raise ValueError(f"模型校验失败，已停止加载 {path}")
    return path


def command(exe, *args):
    result = subprocess.run([str(BIN / (exe + ".exe")), *map(str, args)],
                            capture_output=True, encoding="utf-8", errors="replace")
    if result.returncode:
        raise RuntimeError(result.stderr.strip() or f"{exe} 执行失败")
    return result.stdout


def ffmpeg(*args):
    return command("ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-n", *args)


def probe(path):
    info = json.loads(command("ffprobe", "-v", "error", "-select_streams", "a:0",
                   "-show_entries", "format=duration:format_tags=artist,title:stream=codec_name,sample_rate,channels",
                   "-of", "json", path))
    if not info.get("streams"):
        raise ValueError("文件中没有音轨")
    return info


@lru_cache(maxsize=1)
def separator():
    import torch
    from fractions import Fraction
    from demucs.htdemucs import HTDemucs
    from demucs.states import load_model
    path = checked(DEMUCS)
    # The pinned upstream archive stores the model class and some NumPy scalars.
    allow = [HTDemucs, Fraction, np.core.multiarray.scalar, np.dtype,
             np.dtypes.Float64DType, np.dtypes.Float32DType, np.dtypes.Int64DType]
    with torch.serialization.safe_globals(allow):
        package = torch.load(path, map_location="cpu", weights_only=True)
    if package["klass"] is not HTDemucs:
        raise ValueError("预期 HTDemucs 权重")
    model = load_model(package).eval()
    if model.samplerate != RATE or model.audio_channels != 2:
        raise ValueError("分轨模型的采样率或声道不匹配")
    return model.to("cuda")


def separate(original, dest):
    import torch
    from demucs.apply import apply_model
    model = separator()
    decoded = dest / "stereo.wav"
    ffmpeg("-i", original, "-map", "0:a:0", "-ar", RATE, "-ac", 2,
           "-c:a", "pcm_f32le", decoded)
    audio, _ = sf.read(decoded, dtype="float32", always_2d=True)
    if len(audio) < RATE or not np.isfinite(audio).all():
        raise ValueError("输入音轨太短或包含无效数值")
    x = torch.from_numpy(audio.T.copy())
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std()
    if std < 1e-7:
        raise ValueError("音轨静音或双声道严重反相")
    with torch.no_grad():
        stems = apply_model(model, ((x - mean) / std)[None], device="cuda",
                            shifts=0, split=True, overlap=0.25, progress=False)[0]
    stems = stems.cpu() * std + mean
    v = model.sources.index("vocals")
    for name, track in [("vocals", stems[v]),
                        ("instrumental", sum(t for i, t in enumerate(stems) if i != v))]:
        if not torch.isfinite(track).all():
            raise ValueError("分轨结果包含无效数值")
        sf.write(dest / f"{name}.wav", track.T.numpy(), RATE, subtype="FLOAT")
    decoded.unlink()
    return len(audio)


@lru_cache(maxsize=2)
def converter(voice, version):
    import torch
    import faiss
    folder = f"voices/{voice}/{version}"
    weights = checked(f"{folder}/model.pth")
    index = checked(f"{folder}/model.index")
    for key in SUMS:
        if key.startswith(("shared/hubert_base/", "pitch/")):
            checked(key)
    os.environ.update(weight_root=str(weights.parent), rmvpe_root=str(MODELS / "pitch"),
                      index_root=str(index.parent), outside_index_root=str(index.parent))
    sys.path.insert(0, str(RVC))
    import infer.hubert as hubert
    with chdir(RVC):
        from infer.vc.modules import VC
    from configs.config import Config
    hubert.HUBERT_MODEL_PATH = MODELS / "shared/hubert_base"
    old_args = sys.argv
    try:
        sys.argv = [sys.argv[0]]
        config = Config()
    finally:
        sys.argv = old_args
    if torch.device(config.device).type != "cuda":
        raise RuntimeError("RVC 未识别 NVIDIA 显卡")
    vc = VC(config)
    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=FutureWarning, message=".*weight_norm.*")
        vc.get_vc(weights.name)
    idx = faiss.read_index(str(index))
    if idx.d != (768 if vc.version == "v2" else 256) or idx.ntotal < 8:
        raise ValueError("RVC 模型与索引不匹配")
    return vc, index, {"arch": vc.version, "sample_rate": int(vc.tgt_sr),
                       "f0": int(vc.if_f0), "vectors": idx.ntotal, "dim": idx.d,
                       "device": str(config.device), "precision": str(config.dtype)}


def rms(x):
    return float(np.sqrt(np.mean(x ** 2, dtype=np.float64)))


def encode(source, target, kbps):
    opts = {"flac": ["-c:a", "flac"], "mp3": ["-c:a", "libmp3lame", "-b:a", f"{kbps}k"],
            "wav": ["-c:a", "copy"]}[target.suffix[1:]]
    ffmpeg("-i", source, "-map", "0:a:0", *opts, target)
    return probe(target)["streams"][0]["codec_name"]
