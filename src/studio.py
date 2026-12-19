"""Local song library and Mambo cover runner."""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sqlite3
import sys
import tempfile
import traceback
import uuid
from datetime import datetime
from pathlib import Path

from engine import (ROOT, CACHE, RATE, SUMS, DEMUCS, checked, command, converter,
                    probe, separate, sha)
from release import current, render, publish, VOICES
import yaml
from filelock import FileLock, Timeout

def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    tmp.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def initialize(root):
    for folder in ("00_inbox", "01_library", "03_stems", "04_projects/mambo",
                   "05_output/MP3", "05_output/FLAC", "09_cache", "10_logs", "11_reports"):
        (root / folder).mkdir(exist_ok=True, parents=True)
    db = sqlite3.connect(root / "database.sqlite")
    db.row_factory = sqlite3.Row
    db.executescript("""
        CREATE TABLE IF NOT EXISTS songs(
            id TEXT PRIMARY KEY, sha256 TEXT UNIQUE NOT NULL, filename TEXT NOT NULL,
            original TEXT NOT NULL, created TEXT NOT NULL);
        CREATE TABLE IF NOT EXISTS renders(
            song TEXT NOT NULL, voice TEXT NOT NULL, version TEXT NOT NULL, signature TEXT NOT NULL,
            files TEXT NOT NULL, created TEXT NOT NULL, PRIMARY KEY(song, voice, version));
    """)
    return db


def ingest(root, db, source):
    digest = sha(source)
    known = db.execute("SELECT * FROM songs WHERE sha256=?", (digest,)).fetchone()
    if known:
        if sha(root / known["original"]) != digest:
            raise ValueError("已入库原件校验失败")
        print("跳过重复音源", known["id"], source.name)
        return known["id"]
    info = probe(source)
    n = db.execute("SELECT COALESCE(MAX(CAST(substr(id,2) AS INTEGER)),0)+1 FROM songs").fetchone()[0]
    while (root / "01_library" / f"S{n:06d}").exists():
        n += 1
    sid = f"S{n:06d}"
    dst = root / "01_library" / sid
    stem = "original" + source.suffix.lower()
    with tempfile.TemporaryDirectory(dir=root / "09_cache") as tmp:
        stage = Path(tmp) / sid
        stage.mkdir()
        shutil.copy2(source, stage / stem)
        if sha(stage / stem) != digest:
            raise RuntimeError("复制期间源文件发生变化，请稍后重试")
        if source.with_suffix(".lrc").is_file():
            shutil.copy2(source.with_suffix(".lrc"), stage / "lyrics.lrc")
        save(stage / "metadata.json", dict(id=sid, filename=source.name, sha256=digest,
                                           imported=now(), media=info))
        stage.rename(dst)
    with db:
        db.execute("INSERT INTO songs VALUES(?,?,?,?,?)",
                   (sid, digest, source.name, (dst / stem).relative_to(root).as_posix(), now()))
    print("已入库", sid, source.name)
    return sid


def prepare(root, song):
    original = root / song["original"]
    if sha(original) != song["sha256"]:
        raise ValueError("曲库原件已变动")
    target = root / "03_stems" / song["id"]
    key = {"input": song["sha256"], "separator": SUMS[DEMUCS], "rate": RATE}
    if target.exists():
        data = read_json(target / "analysis.json")
        if data.get("key") != key:
            raise RuntimeError(f"已有不同配置的分轨，已保留，请检查 {target}")
        for name, fingerprint in data["hashes"].items():
            if sha(target / name) != fingerprint:
                raise RuntimeError(f"已保存的分轨有变动，请检查 {name}")
        print("复用已校验的分轨", song["id"])
        return target
    print("正在分轨", song["id"], flush=True)
    with tempfile.TemporaryDirectory(dir=root / "09_cache") as tmp:
        stage = Path(tmp) / "stems"
        stage.mkdir()
        frames = separate(original, stage)
        save(stage / "analysis.json", dict(key=key, frames=frames,
             hashes={f.name: sha(f) for f in stage.glob("*.wav")}, created=now()))
        stage.rename(target)
    return target


def check(root, cfg, preset):
    import torch
    import torchaudio
    import platform
    import ctypes
    import winreg
    from importlib.metadata import version
    from engine import separator
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 未就绪，请检查驱动和项目环境")
    x = torch.ones((64, 64), device="cuda")
    if (x @ x)[0, 0].item() != 64:
        raise RuntimeError("CUDA 矩阵计算失败")
    for key in SUMS:
        checked(key)
    separator()
    _, _, info = converter(cfg["voice"], preset["version"])
    mem = (ctypes.c_ulonglong * 8)()
    mem[0] = 64
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(mem))
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        cpu = winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    data = {"time": now(), "system": platform.platform(), "cpu": cpu, "threads": os.cpu_count(),
            "memory_GiB": round(mem[1] / 2**30, 2),
            "free_GiB": round(shutil.disk_usage(root).free / 2**30, 2),
            "gpu": torch.cuda.get_device_name(), "vram_MiB": torch.cuda.get_device_properties(0).total_memory // 2**20,
            "cuda": torch.version.cuda, "capability": list(torch.cuda.get_device_capability()),
            "python": platform.python_version(), "torch": torch.__version__, "torchaudio": torchaudio.__version__,
            "voice": preset["version"], "demucs": version("demucs"), "rvc": info, "verified_files": len(SUMS),
            "ffmpeg": command("ffmpeg", "-version").splitlines()[0],
            "ffprobe": command("ffprobe", "-version").splitlines()[0]}
    save(root / "11_reports/environment.json", data)
    print(json.dumps(data, ensure_ascii=False, indent=2))


def main():
    ap = argparse.ArgumentParser(description="本地翻唱工作室")
    ap.add_argument("action", choices=["check", "import", "separate", "cover", "batch", "list", "test", "publish", "review", "refine"])
    ap.add_argument("--id", help="仅处理曲库中的这一首歌，如 S000001")
    ap.add_argument("--force", action="store_true", help="再制作一个新版本，保留旧成品")
    ap.add_argument("--model", choices=VOICES, help="卡通曼波 chaye741，备用 mrzky")
    ap.add_argument("--draft", action="store_true", help="仅在工程目录生成试听混音")
    ap.add_argument("--version", help="复听、精修或导出用的版本，如 v002")
    ap.add_argument("--start", type=float, help="选段起点，单位秒")
    ap.add_argument("--end", type=float, help="选段终点，单位秒")
    ap.add_argument("--compare", help="review 用来对照的同曲版本")
    ap.add_argument("--mode", choices=["copy", "render", "retake"], help="借用人声、本段换声或用参考段重唱")
    ap.add_argument("--reference-shift", type=int, choices=range(-5,6), help="参考段相对目标所需升降的半音数")
    ap.add_argument("--reference", type=float, help="同曲参考段起点，单位秒")
    ap.add_argument("--fade-ms", type=int, help="选段两端各自的交叉淡化时长，默认 80 ms")
    ap.add_argument("--smooth-ms", type=int, help="局部换声时音高平滑宽度，默认 0 ms")
    pitch = ap.add_mutually_exclusive_group()
    pitch.add_argument("--original-key", action="store_true", help="人声和伴奏均保持原调")
    pitch.add_argument("--key", type=int, choices=range(-5,6), help="指定伴奏半音数，自动选人声八度")
    pitch.add_argument("--vocal-shift", type=int, help="指定人声半音数，自动匹配伴奏")
    ap.add_argument("--index-rate",type=float,help="检索比例，0 到 1")
    ap.add_argument("--vocal-db",type=float,help="相对人声增益，单位 dB")
    ap.add_argument("--style",choices=["ballad","fast","balanced"],help="慢歌、快歌或均衡混音")
    ap.add_argument('--long', action='store_true', help='test 模式下使用 184 秒合成测试音')
    args = ap.parse_args()
    local = args.action in ("review", "refine")
    if (args.action in ("cover","publish") or local) and not args.id:
        ap.error("请用 --id 指定歌曲编号")
    if bool(args.version) != (args.action=="publish" or local):
        ap.error("review、refine 和 publish 需要 --version，其他命令请勿指定版本")
    if (args.start is None) != (args.end is None) or (args.start is not None and not local):
        ap.error("review 或 refine 选段请同时指定 --start 和 --end")
    if args.compare is not None and args.action != "review":
        ap.error("--compare 仅用于 review")
    if args.action == "refine":
        if args.start is None or not args.mode:
            ap.error("refine 需要 --start、--end 和 --mode")
        if args.reference is None and (args.mode!="render" or args.reference_shift is not None):
            ap.error("借用人声或移调参考旋律需要 --reference")
        if args.mode=="copy" and (args.smooth_ms is not None or args.reference_shift is not None):
            ap.error("copy 不支持平滑或移调")
    elif any(v is not None for v in (args.mode, args.reference, args.reference_shift, args.fade_ms, args.smooth_ms)):
        ap.error("局部编辑参数仅用于 refine")
    if args.vocal_shift is not None and not any(abs(args.vocal_shift-o)<=5 for o in (-12,0,12)):
        ap.error("人声移调需与伴奏相差 0 或 12 个半音，伴奏限 -5 到 +5")
    tuned = args.original_key or any(x is not None for x in
             (args.key,args.vocal_shift,args.index_rate,args.vocal_db,args.style))
    if (tuned or args.draft or args.force) and args.action not in ("cover","batch"):
        ap.error("试调选项仅适用于 cover 和 batch")
    if (args.action=="publish" or local) and args.model:
        ap.error("此操作沿用指定版本的声线，无需指定模型")
    root = ROOT
    cfg = yaml.safe_load((root / "config.yaml").read_text("utf-8"))
    if cfg["voice"] != "mambo" or cfg["separation"] != "htdemucs" or cfg["sample_rate"] != RATE:
        raise ValueError("当前已安装配置为 mambo、htdemucs、44100 Hz")
    preset = yaml.safe_load((root / "06_presets/voices/mambo.yaml").read_text("utf-8"))
    if args.model:
        preset["version"]=args.model
    if args.style=="ballad":
        preset.update(index_rate=.40, protect=.18, rms_mix_rate=.14, vocal_gain_db=-.65)
        preset["mix"].update(high_mid_db=-1.7,consonants=.46,early=.052,tail=.105,decay=.82)
    if args.style=="fast":
        preset.update(index_rate=.40,protect=.17,rms_mix_rate=.12,vocal_gain_db=-.48)
        preset["mix"].update(high_mid_db=-1.75,consonants=.52,early=.045,tail=.066,decay=.48)
    if args.original_key:
        preset["original_key"]=True
    for k,v in (("key",args.key),("vocal_shift",args.vocal_shift),
                ("index_rate",args.index_rate),("vocal_gain_db",args.vocal_db)):
        if v is not None:
            preset[k]=v
    if (not cfg["exports"] or not set(cfg["exports"]) <= {"flac","mp3"}
            or len(set(cfg["exports"]))!=len(cfg["exports"]) or not -12<=cfg["peak_dbfs"]<=-1
            or preset["version"] not in VOICES or not 0<=preset["index_rate"]<=1
            or not 0<=preset["protect"]<=.5 or not 0<=preset["rms_mix_rate"]<=1
            or not -12<=preset["vocal_gain_db"]<=12):
        ap.error("请检查导出格式、峰值、模型和换声参数")
    CACHE.mkdir(exist_ok=True)
    with FileLock(str(CACHE / "studio.lock"), timeout=0):
        db = initialize(root)
        try:
            if args.action == "check":
                check(root, cfg, preset)
                return 0
            if args.action == "test":
                from selftest import run
                run(cfg, preset, repeats=23 if args.long else 1)
                return 0
            errors = []
            inbox = set()
            if args.action in ("batch", "import") and not args.id:
                for f in sorted((root / "00_inbox").iterdir()):
                    if f.is_file() and f.suffix.lower() in cfg["inbox_extensions"]:
                        try:
                            inbox.add(ingest(root, db, f))
                        except Exception as e:
                            print("入库失败", f.name, e)
                            errors.append(dict(source=f.name, error=traceback.format_exc()))
            rows = db.execute("SELECT * FROM songs WHERE (? IS NULL OR id=?) ORDER BY id",
                              (args.id, args.id)).fetchall()
            if args.action in ("batch","import") and not args.id:
                rows = [song for song in rows if song["id"] in inbox]
            if args.id and not rows:
                raise ValueError("未找到歌曲 " + args.id)
            if not rows:
                print("没有待处理歌曲。请将音频放入 00_inbox。")
            for song in rows:
                if args.action == "list":
                    versions = [f"{label} {row['version']}" for model,label in VOICES.items()
                                if (row:=current(db,song["id"],model))]
                    print(song["id"], song["filename"], " / ".join(versions) or "未导出")
                if args.action in ("list", "import"):
                    continue
                try:
                    if args.action == "separate":
                        prepare(root, song)
                    elif local:
                        from refine import run
                        run(root, db, song, cfg, args)
                    elif args.action == "publish":
                        publish(root,db,song,args.version)
                    else:
                        render(root, db, song, cfg, preset, args.force, args.draft, tuned)
                except Exception as e:
                    print("处理失败", song["id"], e)
                    errors.append(dict(id=song["id"], error=traceback.format_exc()))
            if errors:
                log = root / "10_logs" / f"errors-{uuid.uuid4().hex[:10]}.json"
                save(log, errors)
                print("失败记录", log)
            return int(bool(errors))
        finally:
            db.close()


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Timeout:
        sys.exit("已有任务运行，请等它结束。")
