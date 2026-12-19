from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import soundfile as sf

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from audition import (events, harmonicity, lyrics, pitch_repeats, repeats, scan,
                      similarity, tone_cues, listening_points)
from engine import CACHE, RATE
from refine import fade_weights, frame, smooth


class AuditionTest(unittest.TestCase):
    def test_natural_vibrato_and_artificial_steps(self):
        f = 440 * 2**(.06*np.sin(np.arange(300)*.3))
        self.assertFalse(events(f, f)["cues"])
        damaged = f.copy()
        damaged[100:175:4] *= 2**.09
        report = events(damaged, f)
        self.assertGreater(report["after"]["held_max"],10)
        self.assertEqual({r["kind"] for r in report["cues"]},{"added_steps","unstable"})
        fixed = smooth(damaged,16)
        self.assertLess(scan(fixed)[0]["held_max"],4)
        self.assertGreater(np.std(fixed),.7*np.std(f))

    def test_no_bridging_pauses_or_octaves(self):
        f = np.repeat([220.,440.,0.,440.], [60,60,5,40])
        np.testing.assert_allclose(f, smooth(f,35))
        report = events(f,f)
        self.assertEqual(report["after"]["short_gaps"],1)
        self.assertEqual(report["after"]["octaves"],1)
        self.assertEqual(report["after"]["held_max"],0)
        self.assertEqual(scan(f[:10])[0]["held_max"],0)
        self.assertFalse(events(np.zeros(120),np.zeros(120))["cues"])

    def test_repeat_reference_and_key_change(self):
        x = np.repeat([220., 330., 392., 277., 220., 392.],100)
        f = np.r_[x, np.zeros(117), x]
        lines = [(0,"a"),(300,"b"),(718,"a"),(1018,"b")]
        self.assertEqual(repeats(lines,f)[0]["offset"],7.17)
        cues = [dict(kind="unstable",start=11.57)]
        matched = pitch_repeats(f,cues,[])
        self.assertEqual(matched[0]["offset"],7.17)
        self.assertFalse(pitch_repeats(f,cues,matched))
        f[717:] *= 2
        self.assertLess(similarity(x,x*2),.40)
        self.assertFalse(repeats(lines,f))
        self.assertFalse(pitch_repeats(f,cues,[]))

    def test_lyrics_optional_and_multitag(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as d:
            p = Path(d)/"lines.lrc"
            self.assertFalse(lyrics(p))
            p.write_bytes("[00:01.00][00:05.000]念 白！\n[00:03.0]副歌".encode("gb18030"))
            lines = lyrics(p)
            self.assertEqual(lines,[(100,"念白"),(300,"副歌"),(500,"念白")])
            f = np.repeat([300.,400.,500.],400)
            points = listening_points(f,lines)
            self.assertEqual(points["low"][0],0.)
            self.assertEqual(points["high"][0],8.)
            self.assertIn("dense_lyrics",points)
            self.assertNotIn("dense_lyrics",listening_points(f,[]))

    def test_roughness_and_silence(self):
        with tempfile.TemporaryDirectory(dir=CACHE) as d:
            p = Path(d)/"dry.wav"
            f = np.full(200,95.)
            y = np.zeros(2*RATE-440)
            sf.write(p,y,RATE)
            self.assertIsNone(harmonicity(p,0,199))
            self.assertFalse(tone_cues(p,f,0)[0].size)
            y = np.random.default_rng(35).normal(0,.07,len(y))
            sf.write(p,y,RATE)
            self.assertGreater(tone_cues(p,f,0)[0].size,0)
            sf.write(p,.1*np.sin(2*np.pi*95*np.arange(len(y))/RATE),RATE)
            self.assertEqual(tone_cues(p,f,0)[0].size,0)
            self.assertGreater(harmonicity(p,0,199),10)

    def test_time_fades_and_safety(self):
        self.assertEqual(frame(121.36),12136)
        w = fade_weights(RATE,80)
        self.assertEqual(w[0],0)
        self.assertEqual(w[-1],0)
        self.assertEqual(w[RATE//2],1)
        np.testing.assert_array_equal(w,w[::-1])
        for t in [-1, np.nan, np.inf]:
            with self.assertRaises(ValueError):
                frame(t)
        for ms in [0,-1,501]:
            with self.assertRaises(ValueError):
                fade_weights(RATE,ms)
        with self.assertRaises(ValueError):
            smooth(np.array([220, np.nan]),10)
        with self.assertRaises(ValueError):
            smooth(np.array([220, 220]),61)
