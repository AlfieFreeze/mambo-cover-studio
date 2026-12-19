"""Exercise the same library, separation, voice and export path in an isolated folder."""
import tempfile
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from engine import CACHE, RATE, ROOT, probe, sha


def synthetic(path):
    n = 8 * RATE
    t = np.arange(n, dtype=np.float64) / RATE
    # Harmonic vowel-like tones with vibrato, plus stereo chords. No recordings.
    f0 = np.array([220, 261.63, 293.66, 329.63, 293.66, 246.94, 220, 261.63])[t.astype(int)]
    f0 *= 1 + 0.013 * np.sin(2 * np.pi * 5 * t)
    phase = np.cumsum(f0 * 2 * np.pi / RATE)
    lead = np.zeros_like(t)
    for h in range(1, 28):
        amp = sum(np.exp(-0.5 * ((h * f0 - center) / width)**2)
                  for center, width in [(740, 110), (1090, 145), (2440, 160)])
        lead += (amp + 0.16) / h * np.sin(phase * h)
    lead *= 0.48 * np.clip(np.minimum(t % 1, 1 - t % 1) / 0.09, 0, 1)
    chord = np.sin(2 * np.pi * t[:, None] * [110, 164.81]) * 0.08
    sf.write(path, lead[:, None] + chord, RATE, subtype="PCM_16")


def run(cfg, preset, repeats=1):
    from engine import ffmpeg
    from refine import refine
    from studio import initialize, ingest, prepare, render, publish, save, read_json, now
    import torch
    start = time.perf_counter()
    with tempfile.TemporaryDirectory(dir=CACHE, prefix="selftest-") as tmp:
        root = Path(tmp)
        db = initialize(root)
        try:
            f = root / "00_inbox/合成 测试音.wav"
            synthetic(f)
            if repeats > 1:
                single = root / 'original8.wav'
                f.rename(single)
                ffmpeg('-stream_loop', repeats - 1, '-i', single, '-c:a', 'pcm_s16le', f)
            sid = ingest(root, db, f)
            assert ingest(root, db, f) == sid
            song = db.execute("SELECT * FROM songs").fetchone()
            assert song["sha256"] == sha(f)
            stems = prepare(root, song)
            sep_time = time.perf_counter()
            assert sf.info(stems / "vocals.wav").frames == repeats * 8 * RATE
            ver = render(root, db, song, cfg, preset, draft=True)
            assert ver=="v001" and not any(p.is_file() for p in (root/"05_output").rglob("*"))
            publish(root, db, song, ver)
            render(root, db, song, cfg, preset)
            assert db.execute("SELECT count(*) FROM renders").fetchone()[0] == 1
            report = read_json(root / "04_projects" / cfg["voice"] / sid / "v001/quality.json")
            codecs = {}
            for item in report.pop("outputs"):
                assert Path(item).parent==Path('05_output')/Path(item).suffix[1:].upper()
                assert sha(root/item)==report["levels"][Path(item).suffix[1:]]["sha256"]
                metadata = probe(root / item)
                assert abs(float(metadata["format"]["duration"]) - repeats * 8) < 0.15
                codecs[Path(item).suffix] = metadata["streams"][0]["codec_name"]
            assert len(codecs) == len(cfg["exports"])
            assert report["audio"]["frames"] == repeats * RATE * 8 and report["audio"]["peak_dbfs"] <= 0
            parent = root / "04_projects" / cfg["voice"] / sid / ver
            assert report["review_sha256"] == sha(parent/"review.json")
            edited = refine(root, db, song, cfg, parent, (125, 345), "render", smooth_ms=15)
            child = parent.parent / edited
            assert read_json(child/"mix.json")["outside_identical"]
            assert read_json(child/"review.json")["baseline"] == ver
            publish(root, db, song, edited)
            archived = read_json(parent/"quality.json")["outputs"]
            assert len(archived) == len(codecs) and all(
                f.startswith("99_archive/versions/") and (root/f).is_file() for f in archived)
            for item in read_json(child/"quality.json")["outputs"]:
                if item.endswith(".flac"):
                    data = sf.read(root/item, dtype="int32")[0]
                    before = sf.read(parent/"mix.wav", dtype="int32")[0]
                    assert np.array_equal(data[:125*441],before[:125*441])
                    assert np.array_equal(data[345*441:],before[345*441:])
                    assert not np.array_equal(data,before)
            report.update(time=now(), source=f"{repeats * 8}s synthetic vowel tones and chords",
                          codecs=codecs, total_seconds=round(time.perf_counter() - start, 2),
                          import_and_separation_seconds=round(sep_time - start, 2),
                          peak_torch_MiB=round(torch.cuda.max_memory_allocated()/2**20, 1),
                          voice=preset["version"], draft_and_publish=True,
                          deduplication=True, reused_stems=True, local_refinement=True,
                          archive_rotation=True, status="passed")
            name = 'selftest.json' if repeats == 1 else 'long-test.json'
            if preset['version']=='mrzky':
                name = 'mrzky-'+name
            save(ROOT / '11_reports' / name, report)
            print(f"全流程自检通过，详情见 11_reports/{name}")
        finally:
            db.close()
