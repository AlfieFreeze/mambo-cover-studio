"""Non-destructive, sample-bounded repairs of a saved take."""
from pathlib import Path
import shutil
import tempfile

import numpy as np
import soundfile as sf
from scipy.ndimage import gaussian_filter1d

from audition import announce, contour, review, similarity
from auto_pitch import stats
from engine import RATE, rms, sha
from mambo_mix import gain, limit, process_vocal
from release import PIPELINE, VOICES, finish_draft, new_project, project_dir

HOP = RATE // 100


def frame(t):
    if not np.isfinite(t) or t < 0:
        raise ValueError("时间应为非负秒数")
    return round(t*100)


def smooth(f, ms):
    """Filter log pitch inside voiced runs. Never bridge a gap or a large leap."""
    out = contour(f).copy()
    if not 0 <= ms <= 60:
        raise ValueError("平滑宽度限 0 到 60 ms")
    if not ms:
        return out
    voiced = np.flatnonzero(out > 0)
    notes = np.log2(out[voiced])
    split = (np.diff(voiced)>1) | (np.abs(np.diff(notes)) > 3/12)
    for idx in np.split(voiced, np.flatnonzero(split)+1):
        if len(idx)>2:
            out[idx] = 2**gaussian_filter1d(np.log2(out[idx]), ms/10, mode="nearest")
    return out


def fade_weights(n, ms):
    width = round(ms*RATE/1000)
    if width < 2 or width*2 > n:
        raise ValueError("交叉淡化必须大于零且不超过选段长度的一半")
    ramp = np.sin(np.linspace(0,np.pi/2,width))**2
    w = np.ones(n,dtype="float32")
    w[:width], w[-width:] = ramp, ramp[::-1]
    return w


def read_audio(path, channels, frames, start=0, stop=None):
    info = sf.info(path)
    if info.channels!=channels or info.samplerate!=RATE or info.frames!=frames:
        raise ValueError(f"音频格式或时长不符 {path.name}")
    data = sf.read(path, start=start, stop=stop, dtype="float32")[0]
    if not np.isfinite(data).all():
        raise ValueError(f"音频含无效值 {path.name}")
    return data


def parent_info(project, song, cfg):
    from studio import read_json
    settings = read_json(project/"config.json")
    quality = read_json(project/"quality.json")
    mix = read_json(project/"mix.json")
    if "take" in settings:
        take = settings["take"]
        settings = dict(song=take["source"]["sha256"], preset=take["settings"],
                        model_hashes=take["checksums"], config=cfg, pipeline=PIPELINE)
        settings["preset"]["mix"] = {k:mix[k] for k in
            ("high_mid_db","consonants","early","tail","decay","target_lufs")}
        settings["preset"]["vocal_gain_db"] = mix["vocal_db"]
    if settings["song"]!=song["sha256"] or settings["preset"]["version"] not in VOICES:
        raise ValueError("父工程与曲库或声线不匹配")
    for key, name in (("master_sha256","mix.wav"),("settings_sha256","config.json"),
                      ("pitch_sha256","pitch_hz.npy")):
        if key in quality and quality[key] != sha(project/name):
            raise ValueError(f"父工程文件校验失败 {name}")
    return settings, mix


def rerender(root, stems, preset, f, shift, span, frames):
    """Two seconds of input context on either side, discarded before the splice."""
    from mambo_take import render_voice
    a,b = span
    first, last = max(0,a-200), min(len(f),b+200)
    src = read_audio(stems/"vocals.wav", 2, frames, first*HOP, min(frames,last*HOP))
    with tempfile.TemporaryDirectory(dir=root/"09_cache") as tmp:
        path = Path(tmp)
        sf.write(path/"vocals.wav",src,RATE,subtype="FLOAT")
        details,cuts = render_voice(path,path,f[first:last],preset,shift,0)
        dry = read_audio(path/"converted.wav",1,len(src))
        wet = process_vocal(src,dry,preset)
    take = slice((a-first)*HOP,(b-first)*HOP)
    return dry[take], wet[take], dict(details, context_frame=first, local_cuts=cuts)


def refine(root, db, song, cfg, parent, span, mode, reference=None, fade_ms=80, smooth_ms=0,
           reference_shift=0):
    from studio import prepare, read_json, save
    sid = song["id"]
    settings, mix = parent_info(parent,song,cfg)
    preset = settings["preset"]
    frames = mix["frames"]
    a,b = span
    if not 0 <= a < b <= frames//HOP or b-a < 20:
        raise ValueError("精修片段越界或不足 0.2 秒")
    if (mode not in ("copy","render","retake") or (mode!="render" and reference is None)
            or (mode=="copy" and (smooth_ms or reference_shift))
            or (reference_shift and reference is None) or not -5<=reference_shift<=5):
        raise ValueError("无效的局部重制方式")
    w = fade_weights((b-a)*HOP,fade_ms)
    wet_w = w[:,None]
    sel = slice(a*HOP,b*HOP)
    stems = prepare(root,song)
    pitch = contour(np.load(parent/"pitch_hz.npy"))
    raw = contour(np.load(parent/"f0_raw.npy"))
    if len(raw)!=len(pitch) or abs(len(pitch)-frames/HOP)>1:
        raise ValueError("音高曲线长度异常")
    plan = read_json(parent/"pitch.json")
    shift = plan["selected"]["voice"]
    old = pitch[a:b].copy()
    edit = dict(parent=parent.name, parent_sha256=sha(parent/"mix.wav"), mode=mode,
                start=a/100,end=b/100,fade_ms=fade_ms,smooth_ms=smooth_ms)
    if reference is not None:
        end = reference+b-a
        if reference<0 or end*HOP>frames or (reference<b and end>a):
            raise ValueError("参考段越界或与修复段重叠")
        # A single contiguous reference, never alternating frame by frame.
        donor = pitch[reference:end] * 2**(reference_shift/12)
        score = similarity(old,donor)
        if score < .40:
            raise ValueError("参考段与目标旋律差异较大，请核对时刻、节奏或转调")
        edit.update(reference=reference/100, reference_shift=reference_shift, similarity=round(score,4))
        pitch[a:b] = donor
    pitch[a:b] = smooth(pitch[a:b],smooth_ms)
    dry = read_audio(parent/"converted.wav",1,frames)
    wet = read_audio(parent/"processed.wav",2,frames)
    master = read_audio(parent/"mix.wav",2,frames)
    if mode=="copy":
        source = slice(reference*HOP,end*HOP)
        new_dry, new_wet = dry[source].copy(), wet[source].copy()
        model = dict(voice=preset["version"],source=parent.name,method="copy")
    elif mode=="retake":
        # Re-sing the cleaner performance in the destination key, including
        # its input context. Only the chosen destination interval is replaced.
        guide = contour(np.load(parent/"pitch_hz.npy")) * 2**(reference_shift/12)
        guide[reference:end] = pitch[a:b]
        new_dry,new_wet,model = rerender(root,stems,preset,guide.astype("float32"),
                                         shift,(reference,end),frames)
    else:
        new_dry,new_wet,model = rerender(root,stems,preset,pitch.astype("float32"),shift,span,frames)
    if min(rms(new_wet),rms(wet[sel])) < 1e-6:
        raise ValueError("待处理人声或参考人声静音")
    match = np.clip(rms(wet[sel])/rms(new_wet),.71,1.41)
    edit["level_match_db"] = round(float(20*np.log10(match)),3)
    new_wet *= match
    new_dry *= match
    backing = parent/"backing.wav"
    if not backing.exists() and plan["selected"]["backing"]:
        raise FileNotFoundError("缺少原工程移调伴奏")
    music = read_audio(backing if backing.exists() else stems/"instrumental.wav",
                       2,frames,sel.start,sel.stop)
    candidate = (music+new_wet)*gain(mix["gain_db"])
    edit["selection_reduction_db"] = limit(candidate,settings["config"]["peak_dbfs"])
    # Crossfade against the *mastered* parent so no gain, limiter or reverb
    # calculation can change any sample outside the requested interval.
    master[sel] += wet_w*(candidate-master[sel])
    wet[sel] += wet_w*(new_wet-wet[sel])
    dry[sel] += w*(new_dry-dry[sel])
    project = new_project(root,db,sid)
    print("局部重制",sid,parent.name,"→",project.name,flush=True)
    save(project/"config.json",dict(settings,local_edit=edit))
    if backing.exists():
        shutil.copyfile(backing,project/"backing.wav")
    shutil.copyfile(parent/"f0_raw.npy",project/"f0_raw.npy")
    pitch = pitch.astype("float32")
    np.save(project/"pitch_hz.npy",pitch)
    plan = dict(selected=plan["selected"], local_edit=edit, **stats(raw,pitch))
    save(project/"pitch.json",plan)
    model.update(auto_pitch=plan)
    sf.write(project/"converted.wav",dry,RATE,subtype="FLOAT")
    sf.write(project/"processed.wav",wet,RATE,subtype="FLOAT")
    sf.write(project/"mix.wav",master,RATE,subtype="PCM_24")
    check = read_audio(project/"mix.wav",2,frames)
    if not (np.array_equal(check[:sel.start],master[:sel.start])
            and np.array_equal(check[sel.stop:],master[sel.stop:])):
        raise ValueError("选段外的 PCM 样本发生变化")
    report = dict(frames=frames, sample_rate=RATE, duration_sec=frames/RATE,
                  gain_db=mix["gain_db"], peak_dbfs=round(float(20*np.log10(abs(check).max())),3),
                  outside_identical=True, local_edit=edit)
    finish_draft(root,sid,project,report,model,parent,span)
    print("待试听",project/"mix.wav")
    return project.name


def run(root, db, song, cfg, args):
    sid = song["id"]
    project = project_dir(root,sid,args.version)
    span = (frame(args.start),frame(args.end)) if args.start is not None else None
    if args.action=="review":
        parent_info(project,song,cfg)
        if span and not 0<=span[0]<span[1]<=sf.info(project/"mix.wav").frames//HOP:
            raise ValueError("复听范围无效")
        prev = project_dir(root,sid,args.compare) if args.compare else None
        if prev:
            parent_info(prev,song,cfg)
        report = review(project,root/"01_library"/sid/"lyrics.lrc",prev,span)
        announce(report)
        return
    refine(root,db,song,cfg,project,span,args.mode,
           frame(args.reference) if args.reference is not None else None,
           80 if args.fade_ms is None else args.fade_ms, args.smooth_ms or 0,
           args.reference_shift or 0)
