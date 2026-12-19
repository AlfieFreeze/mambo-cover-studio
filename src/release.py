"""Keep tuning takes private to a project. Publish only verified full songs."""
import json
from pathlib import Path
import re
import tempfile

import soundfile as sf
from mutagen.flac import FLAC
from mutagen.id3 import ID3, TIT2, TPE1, COMM

from engine import RATE, SUMS, TOOLS, encode, sha
from mambo_mix import mix, measure

VOICES = {"chaye741": "卡通曼波", "mrzky": "MRZKY"}
PIPELINE = 2


def current(db, sid, model):
    rows = db.execute("SELECT * FROM renders WHERE song=? AND voice='mambo' ORDER BY created DESC", (sid,))
    for row in rows:
        files = json.loads(row["files"])
        if not files or not all(f.startswith("05_output/") for f in files):
            continue
        config = json.loads(row["signature"])
        preset = config.get("preset") or config["take"]["settings"]
        if preset["version"] == model:
            return row


def project_dir(root, sid, version):
    if not re.fullmatch(r"S\d{6,}",sid) or not re.fullmatch(r"v\d{3,}",version):
        raise ValueError("无效的歌曲或版本号")
    return root / "04_projects/mambo" / sid / version


def outputs(root, row):
    from studio import read_json
    folder = project_dir(root, row["song"], row["version"])
    report = read_json(folder / "quality.json")
    files = json.loads(row["files"])
    if report["outputs"] != files:
        raise ValueError("数据库与工程的成品路径不一致")
    for name in files:
        p = root / name
        fmt = p.suffix[1:]
        if p.resolve().parent != root.resolve() / "05_output" / fmt.upper():
            raise ValueError("成品路径异常")
        if p.exists() and sha(p) != report["levels"][fmt]["sha256"]:
            raise ValueError(f"成品已被修改，保留原文件供复核 {name}")
    return files, report, folder


def new_project(root, db, sid):
    base = root / "04_projects/mambo" / sid
    base.mkdir(parents=True, exist_ok=True)
    numbers = [int(p.name[1:]) for p in base.iterdir() if re.fullmatch(r"v\d+", p.name)]
    numbers.extend(int(r[0][1:]) for r in db.execute("SELECT version FROM renders WHERE song=?", (sid,)))
    project = project_dir(root, sid, f"v{1 + max(numbers, default=0):03d}")
    project.mkdir()
    return project


def finish_draft(root, sid, project, report, details, previous=None, span=None):
    from audition import announce, review
    from studio import save, now
    save(project / "mix.json", report)
    audit = review(project, root/"01_library"/sid/"lyrics.lrc", previous, span)
    save(project / "review.json", audit)
    announce(audit)
    save(project / "quality.json", dict(audio=report, model=details, outputs=[], created=now(),
         master_sha256=sha(project / "mix.wav"), settings_sha256=sha(project / "config.json"),
         review_sha256=sha(project / "review.json"), pitch_sha256=sha(project / "pitch_hz.npy")))


def render(root, db, song, cfg, preset, force=False, draft=False, tuned=False):
    from studio import prepare, save
    from auto_pitch import auto_convert
    sid = song["id"]
    model = preset["version"]
    if model not in VOICES:
        raise ValueError("未启用的声音模型")
    settings = dict(config=cfg, preset=preset, song=song["sha256"], pipeline=PIPELINE,
                    rvc=(TOOLS / "rvc-revision.txt").read_text().strip(),
                    model_hashes={k:v for k,v in SUMS.items() if not k.startswith("voices/")
                                  or k.startswith(f"voices/mambo/{model}/")})
    previous = current(db, sid, model)
    if previous and not (force or draft) and (not tuned or json.loads(previous["signature"]) == settings):
        files, _, _ = outputs(root, previous)
        if all((root / f).is_file() for f in files):
            print("已有成品", sid, previous["version"], *files, sep="\n")
            return previous["version"]
    stems = prepare(root, song)
    project = new_project(root, db, sid)
    ver = project.name
    save(project / "config.json", settings)
    print("正在换声", sid, ver, VOICES[model], flush=True)
    details = auto_convert(stems, project, preset)
    report = mix(stems, project, preset, cfg["peak_dbfs"])
    finish_draft(root, sid, project, report, details)
    if draft:
        print("待试听", project / "mix.wav")
    else:
        publish(root, db, song, ver)
    return ver


def tag(p, title, label):
    note = f"非官方 AI 翻唱，声音模型 {label}。"
    if p.suffix == ".flac":
        f = FLAC(p)
        f["title"], f["artist"], f["description"] = title, "曼波（AI 翻唱）", note
        f.save()
    else:
        f = ID3(p)
        f.add(TIT2(encoding=3, text=title))
        f.add(TPE1(encoding=3, text="曼波（AI 翻唱）"))
        f.add(COMM(encoding=3, lang="zho", desc="", text=note))
        f.save(p, v2_version=3)


def stage(master, temp, title, label, cfg, frames):
    levels = {}
    for fmt in cfg["exports"]:
        if fmt not in ("flac","mp3"):
            raise ValueError("仅支持 FLAC 和 MP3")
        p = temp / ("audio." + fmt)
        codec = encode(master, p, cfg["mp3_kbps"])
        tag(p, title, label)
        info = sf.info(p)
        level = measure(p)
        if (codec != fmt or info.samplerate != RATE or info.channels != 2 or info.frames != frames
                or not -25 < level["i"] < -10 or not level["tp"] < -0.5):
            raise ValueError(f"成品时长、格式或电平异常 {p.name} {level}")
        levels[fmt] = dict(**level, codec=codec, rate=RATE, frames=frames, sha256=sha(p))
    return levels


def publish(root, db, song, version):
    """Promote the exact auditioned mix. Preserve superseded audio and its catalog row."""
    from studio import read_json, save, now
    sid = song["id"]
    project = project_dir(root, sid, version)
    quality = project / "quality.json"
    report = read_json(quality)
    settings = read_json(project / "config.json")
    if report["outputs"] or settings.get("pipeline") != PIPELINE:
        raise ValueError("请选择尚未导出的试调版本")
    master = project / "mix.wav"
    if (settings["song"] != song["sha256"] or sha(root/song["original"]) != song["sha256"]
            or sha(master) != report["master_sha256"]
            or sha(project/"config.json") != report["settings_sha256"]):
        raise ValueError("原曲、混音或配置校验失败")
    for key, name in (("review_sha256", "review.json"), ("pitch_sha256", "pitch_hz.npy")):
        if key in report and sha(project/name) != report[key]:
            raise ValueError(f"试听后文件已变动 {name}")
    model = settings["preset"]["version"]
    label = VOICES[model]
    title = re.sub(r"_EM$", "", Path(song["filename"]).stem, flags=re.I)[:70].rstrip(" .")
    title = f"{title}（{label}）"
    previous = current(db, sid, model)
    if previous:
        oldfiles, oldreport, oldproject = outputs(root, previous)
    with tempfile.TemporaryDirectory(dir=root/"09_cache") as tmp:
        temp = Path(tmp)
        levels = stage(master, temp, title, label, settings["config"], report["audio"]["frames"])
        files = [f"05_output/{fmt.upper()}/【曼波翻唱】{title}[{sid}-{version}].{fmt}" for fmt in levels]
        moves = []
        if previous:
            history = []
            for name in oldfiles:
                src = root / name
                dst = root / "99_archive/versions" / sid / previous["version"] / src.name
                if not dst.resolve().is_relative_to(root.resolve()/"99_archive"):
                    raise ValueError("备份路径异常")
                if src.exists():
                    moves.append((src,dst))
                    history.append(dst.relative_to(root).as_posix())
        moves.extend((temp / ("audio."+fmt), root / name) for fmt,name in zip(levels,files))
        for src,dst in moves:
            if dst.exists() or not src.is_file():
                raise FileExistsError(dst)
            dst.parent.mkdir(parents=True,exist_ok=True)
        done = []
        try:
            with db:
                for src,dst in moves:
                    src.rename(dst)
                    done.append((src,dst))
                if previous:
                    db.execute("UPDATE renders SET files=? WHERE song=? AND voice='mambo' AND version=?",
                               (json.dumps(history,ensure_ascii=False),sid,previous["version"]))
                    save(oldproject/"quality.json", dict(oldreport,outputs=history))
                db.execute("INSERT INTO renders VALUES(?,?,?,?,?,?)", (sid,"mambo",version,
                           json.dumps(settings,sort_keys=True),json.dumps(files,ensure_ascii=False),now()))
                save(quality,dict(report,outputs=files,levels=levels,published=now()))
        except BaseException:
            for src,dst in reversed(done):
                dst.rename(src)
            if previous:
                save(oldproject/"quality.json",oldreport)
            save(quality,report)
            raise
    print("已输出",*files,sep="\n")
