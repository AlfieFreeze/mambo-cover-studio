import sys
import unittest
from pathlib import Path

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
import numpy as np
from auto_pitch import repair, stats, key_plan


class TestPitch(unittest.TestCase):
    def test_short_gap(self):
        f=np.r_[np.full(20,240.),0,0,np.full(10,245.),[0]*4,np.full(15,240.)]
        out=repair(f)
        self.assertTrue(240<out[20]<out[21]<245)
        self.assertTrue(np.all(out[32:36]==0))

    def test_one_octave_jump(self):
        f=np.repeat([200.,400.],60)
        np.testing.assert_allclose(repair(f),f)

    def test_flips_and_vibrato(self):
        f=430+7*np.sin(np.arange(600)*.33)
        wrong=f.copy()
        for i in range(80,440,60):
            wrong[i:i+9]/=2
        out=repair(wrong)
        np.testing.assert_allclose(out,f,rtol=1e-5)
        self.assertEqual(stats(wrong,out)['remaining_jumps'],0)

    def test_harmonic_consistency(self):
        for hz in [115.,169.,223.,350.,444.,550.,720.]:
            scores=key_plan(np.linspace(.8,1.2,500)*hz)
            for row in scores:
                self.assertEqual((row['voice']-row['backing'])%12,0)
                self.assertLessEqual(abs(row['backing']),5)
            if hz<200:
                self.assertGreater(scores[0]['voice'],0)
        self.assertEqual(key_plan(np.zeros(700))[0]['voice'],0)

    def test_nan(self):
        with self.assertRaises(ValueError):
            repair([220.,float('nan')])

    def test_force_original_key(self):
        import tempfile
        from unittest.mock import patch
        from auto_pitch import auto_convert
        from engine import CACHE
        with tempfile.TemporaryDirectory(dir=CACHE) as tmp:
            folder=Path(tmp)
            raw=np.full(700,175.,dtype='float32')
            with patch('mambo_take.render_voice',return_value=({},[0,700])) as render:
                plan=auto_convert(folder,folder,{'original_key':True},raw)['auto_pitch']
                self.assertNotEqual(plan['candidates'][0]['voice'],0)
                self.assertEqual(render.call_args.args[-2:],(0,0))
                self.assertEqual(plan['selected']['voice'],0)
