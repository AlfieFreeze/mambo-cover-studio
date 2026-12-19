"""Listening cues, not a score. All pitch indices are 10 ms, before transposition."""
from itertools import combinations
import re

import numpy as np
import soundfile as sf
from scipy.ndimage import maximum_filter1d, minimum_filter1d
from scipy.signal import resample_poly
from engine import RATE

WINDOW = 92
MIN_PITCH = 75


def contour(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or not x.size or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError("无效的音高曲线")
    return x


def steps(x):
    voiced = x > 0
    return np.abs(np.diff(1200 * np.log2(np.maximum(x, 1)))) * (voiced[1:] & voiced[:-1])


def counts(mask, n):
    c = np.cumsum(np.r_[0, mask], dtype=np.int64)
    return c[n:] - c[:-n]


def scan(x):
    x = contour(x)
    d = steps(x)
    # Only look for dense small jumps on sustained notes, not moving melodies.
    windows = counts(d > 75, WINDOW - 1)
    lo = minimum_filter1d(x, WINDOW)[WINDOW//2:WINDOW//2+len(windows)]
    hi = maximum_filter1d(x, WINDOW)[WINDOW//2:WINDOW//2+len(windows)]
    held = (lo > 0) & (hi < lo * 2**(4/12))
    octaves = (d > 940) & (d < 1460)
    voiced = np.flatnonzero(x > 0)
    gap = np.diff(voiced) - 1
    near = np.abs(np.diff(1200 * np.log2(x[voiced]))) < 110
    holes = voiced[:-1][near & (gap >= 3) & (gap <= 8)] + 1
    return dict(jumps=int(np.sum(d > 75)), octaves=int(octaves.sum()),
                short_gaps=len(holes), held_max=int((windows*held).max(initial=0))), (
                    windows, held, np.flatnonzero(octaves)+1, holes)


def excerpt(x):
    summary, _ = scan(x)
    d = steps(x)
    summary['max_step_cents'] = round(float(d.max(initial=0)), 1)
    return summary


def tone_cues(path, f, shift):
    """Periodicity around the target period, measured only on stable voiced frames."""
    audio, sr = sf.read(path, dtype="float32", always_2d=True)
    if sr != RATE or abs(len(audio) / 441 - len(f)) > 1 or not np.isfinite(audio).all():
        raise ValueError("干声与音高曲线不匹配")
    y = resample_poly(audio.mean(axis=1), 40, 147)
    hz = f * 2**(shift/12)
    center = np.arange(3, len(f)-3, 2)
    valid = ((hz >= MIN_PITCH) & (hz <= 900) &
             (maximum_filter1d(hz, 5) < 1.08 * minimum_filter1d(hz, 5)))
    max_lag = int(np.ceil(12000*1.05/MIN_PITCH))
    center = center[valid[center] & (120*center + 239 + max_lag < len(y))]
    scores = np.full(len(f), np.nan)
    for k in range(0, len(center), 500):
        i = center[k:k+500]
        starts = 120*i[:, None] + np.arange(-240, 240)
        a = y[starts]
        energy = (a*a).sum(1)
        lag = 12000/hz[i]
        best = np.zeros(len(i))
        for scale in (.95, .975, 1, 1.025, 1.05):
            b = y[starts+np.rint(lag*scale).astype(int)[:, None]]
            best = np.maximum(best, (a*b).sum(1) / np.sqrt(energy*(b*b).sum(1)+1e-12))
        scores[i] = np.where(energy/480 > 1e-5, best, np.nan)
    # A consonant or a harmony may also be aperiodic. Require a cluster.
    low = counts(scores < .57, 40)
    return np.flatnonzero(low >= 9), int(np.count_nonzero(np.abs(audio) >= .999))


def harmonicity(path, a, b):
    """Median dry vocal HNR. Compare like for like, never use as a release gate."""
    import parselmouth
    hop = RATE // 100
    start = max(0, a-50)
    y, sr = sf.read(path, start=start*hop, stop=(b+50)*hop, dtype="float32", always_2d=True)
    if sr != RATE or len(y) < sr//10:
        return None
    sound = parselmouth.Sound(y.mean(axis=1), sampling_frequency=sr)
    h = sound.to_harmonicity_cc(time_step=.01, minimum_pitch=MIN_PITCH,
                                silence_threshold=.12, periods_per_window=4)
    t = h.xs() + start/100
    v = h.values[0]
    v = v[(t >= a/100) & (t < b/100) & np.isfinite(v) & (v > -100)]
    return round(float(np.median(v)), 2) if len(v) >= 10 else None


def events(f, baseline):
    summary, (win, held, octaves, holes) = scan(f)
    before, (other, _, _, _) = scan(baseline)
    found = []
    def add(label, i, length, value):
        found.append(dict(kind=label, start=float(i/100), end=float((i+length)/100),
                          count=int(value)))
    # Non-maximum suppression prevents reporting the same vowel at every frame.
    for kind, scores, threshold in (("added_steps", win-other, 4), ("unstable", win, 6)):
        scores = np.where(held, scores, 0)
        while scores.max(initial=0) >= threshold:
            i = int(np.argmax(scores))
            add(kind, i, WINDOW, scores[i])
            scores[max(0,i-WINDOW+1):i+WINDOW] = 0
    for label, indices in (("octave", octaves), ("short_gap", holes)):
        for group in np.split(indices, np.flatnonzero(np.diff(indices)>40)+1):
            if len(group):
                add(label, group[0], group[-1]-group[0]+(8 if label=="short_gap" else 1), len(group))
    return dict(before=before, after=summary, cues=found)


def lyrics(path):
    if not path.exists():
        return []
    data = path.read_bytes()
    try:
        text = data.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = data.decode("gb18030", errors="replace")
    lines = []
    for row in text.splitlines():
        label = re.sub(r"\[[^\]]*\]", "", row)
        label = re.sub(r"[\W_]+", "", label).casefold()
        if not label:
            continue
        for m, s in re.findall(r"\[(\d{1,3}):(\d{1,2}(?:\.\d+)?)\]", row):
            lines.append((int(m)*6000 + round(100*float(s)), label))
    return sorted(set(lines))


def similarity(target, donor):
    both = (target>0) & (donor>0)
    if both.sum() < max(12, .35*len(target)):
        return 0.
    cents = np.abs(1200*np.log2(target[both]/donor[both]))
    return float(np.mean(np.exp(-cents / 130)) * both.sum() / np.sum((target>0) | (donor>0)))


def repeats(lines, f):
    # LRC proposes groups. Pitch and voicing reject key changes and refine timing.
    result = []
    for i, j in combinations(range(len(lines)-1), 2):
        t, name = lines[j]
        ref = lines[i][0]
        if t-ref < 250 or name != lines[i][1]:
            continue
        if i and lines[i-1][1] == lines[j-1][1] and abs((t-ref)-(lines[j-1][0]-lines[i-1][0])) <= 30:
            continue
        n = 1
        while (j+n < len(lines) and i+n < j and lines[i+n][1]==lines[j+n][1]
               and abs(lines[j+n][0]-lines[i+n][0]-(t-ref)) <= 30):
            n += 1
        if n < 2:
            continue
        length = min(len(f)-t, t-ref, lines[j+n-1][0]-t+360, lines[i+n][0]-ref)
        if length < 180:
            continue
        target = f[t:t+length:3]
        best, offset = max((similarity(target, f[k:k+length:3]), t-k)
                           for k in range(max(0,ref-30), min(ref+31,len(f)-length+1)))
        if best >= .50:
            result.append(dict(start=t/100, end=(t+length)/100, reference=(t-offset)/100,
                               offset=offset/100, lines=n, similarity=round(best,3)))
    return sorted(result, key=lambda v: (v["start"], -v["similarity"]))


def pitch_repeats(f, cues, known):
    """Look for an audition reference even without lyrics. Never splice automatically."""
    length = 600
    if len(f) < length*2:
        return []
    result = []
    windows = np.lib.stride_tricks.sliding_window_view(f, length)
    attempts = 0
    for cue in cues:
        if cue["kind"] not in ("unstable", "added_steps", "weak_periodicity"):
            continue
        t = cue["start"]
        if any(r["start"] <= t < r["end"] for r in known + result):
            continue
        start = min(max(0, round(t*100)-440), len(f)-length)
        target = f[start:start+length]
        v = target[target>0]
        if len(v)<length*.45 or np.percentile(v,90) < np.percentile(v,10)*2**.25:
            continue
        if attempts >= 10:
            break
        attempts += 1
        # Coarse search every 30 ms, then check all frames around the best match.
        x = target[::6]
        top, ref = 0., 0
        for i in range(0,len(windows),3072):
            w = windows[i:i+3072:3,::6]
            delta = np.abs(1200*np.log2(np.maximum(x,1)/np.maximum(w,1)))
            score = (np.exp(-delta/130)*((w>0)&(x>0))).sum(1)
            score /= np.maximum(1,((w>0)|(x>0)).sum(1))
            score[np.abs(i+3*np.arange(len(w))-start)<length] = 0
            k = int(np.argmax(score))
            if score[k] > top:
                top, ref = score[k], i+3*k
        if top < .50:
            continue
        best,k = max((similarity(target,windows[j]),j)
                     for j in range(max(0,ref-5),min(len(windows),ref+6))
                     if abs(start-j)>=length)
        if best >= .58:
            result.append(dict(start=start/100,end=(start+length)/100,reference=k/100,
                               offset=(start-k)/100,lines=0,similarity=round(best,3)))
        if len(result)>=4:
            break
    return result


def listening_points(f, lines):
    """Suggest ordinary singing to audition alongside the anomaly cues."""
    n = min(400,len(f))
    choices = []
    for i in range(0,len(f)-n+1,50):
        x = f[i:i+n]
        v = x[x>0]
        if len(v) >= n*.5:
            choices.append((float(np.median(v)), i))
    points = {}
    if choices:
        for label, (_,i) in (("low",min(choices)), ("high",max(choices))):
            points[label] = [i/100,(i+n)/100]
    # LRC character density is only a hint, especially for languages with spaces.
    dense = [(len(label)/(b-a), a, b) for (a,label),(b,_) in zip(lines,lines[1:])
             if 100<=b-a<=800 and b<=len(f) and np.mean(f[a:b]>0)>.45]
    if dense:
        _,a,b = max(dense)
        points["dense_lyrics"] = [a/100,b/100]
    return points


def review(project, lrc, previous=None, span=None):
    from studio import read_json
    raw = contour(np.load(project/"f0_raw.npy"))
    f = contour(np.load(project/"pitch_hz.npy"))
    baseline = contour(np.load(previous/"pitch_hz.npy")) if previous else raw
    if not (len(f) == len(raw) == len(baseline)):
        raise ValueError("比较曲线长度不一致")
    report = events(f, baseline)
    lines = lyrics(lrc)
    report.update(raw=scan(raw)[0], baseline=previous.name if previous else "raw",
                  repeats=repeats(lines,f), listening_points=listening_points(f,lines),
                  step_cents=75, window_ms=920)
    shift = read_json(project/"pitch.json")["selected"]["voice"]
    rough, hot = tone_cues(project/"converted.wav", f, shift)
    report["dry_samples_above_0_999"] = hot
    for group in np.split(rough, np.flatnonzero(np.diff(rough)>40)+1):
        if len(group):
            report["cues"].append(dict(kind="weak_periodicity", start=float(group[0]/100),
                                       end=float((group[-1]+40)/100)))
    info = sf.info(project/"mix.wav")
    if info.frames != sf.info(project/"converted.wav").frames or info.samplerate != RATE:
        raise ValueError("混音与换声干声长度或采样率不符")
    report["repeats"].extend(pitch_repeats(f, report["cues"], report["repeats"]))
    report["cues"].sort(key=lambda row: row["start"])
    if span:
        a,b = span
        selection = dict(start=a/100, end=b/100, before=excerpt(baseline[a:b]),
                         after=excerpt(f[a:b]))
        selection["after"]["dry_hnr_db"] = harmonicity(project/"converted.wav", a, b)
        if previous:
            selection["before"]["dry_hnr_db"] = harmonicity(previous/"converted.wav", a, b)
        report["selection"] = selection
    return report


def announce(report):
    kinds = {"added_steps":"新增跳动", "unstable":"持续音波动", "octave":"八度", "short_gap":"疑似掉音",
             "weak_periodicity":"周期性偏弱"}
    a, b = report["before"], report["after"]
    for tag, label in (("low","低音"), ("high","高音"), ("dense_lyrics","密集歌词")):
        if tag in report["listening_points"]:
            start,end = report["listening_points"][tag]
            print(f"{label}抽听 {start:.2f}–{end:.2f} 秒")
    print(f"持续音 920 ms 内最多跳动 {a['held_max']} → {b['held_max']}，八度跳变 {a['octaves']} → {b['octaves']}")
    cues = sorted(report["cues"], key=lambda c: (list(kinds).index(c["kind"]), -c.get("count",0)))
    shown = []
    for c in cues:
        if any(c["start"]<e and c["end"]>s for s,e in shown):
            continue
        print(f"复听 {c['start']:.2f}–{c['end']:.2f} 秒  {kinds[c['kind']]}")
        shown.append((c["start"],c["end"]))
        if len(shown)==8:
            break
    if report.get("selection"):
        print("选段对比", report["selection"])
    for r in report["repeats"][-4:]:
        label = "重复段" if r["lines"] else "相似旋律（需核对歌词）"
        print(f"{label} {r['start']:.2f} 秒，可对照 {r['reference']:.2f} 秒，偏移 {r['offset']:.2f} 秒")
