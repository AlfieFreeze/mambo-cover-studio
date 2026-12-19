import json
from pathlib import Path
import sqlite3
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import yaml
import numpy as np
import soundfile as sf
from auto_pitch import choose
from engine import CACHE, ROOT, RATE, sha
from refine import refine
import release
from selftest import synthetic
import studio


class ReleaseTest(unittest.TestCase):
    def setUp(self):
        scratch = tempfile.TemporaryDirectory(dir=CACHE)
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.db = studio.initialize(self.root)
        self.addCleanup(self.db.close)
        self.sid = "S000001"
        self.song = self.root / "00_inbox" / "示例 #1_EM.wav"
        synthetic(self.song)
        studio.ingest(self.root,self.db,self.song)
        self.row = self.db.execute("SELECT * FROM songs").fetchone()
        self.cfg = yaml.safe_load((ROOT/"config.yaml").read_text("utf8"))
        self.preset = yaml.safe_load((ROOT/"06_presets/voices/mambo.yaml").read_text("utf8"))

    def draft(self, ver, model="chaye741"):
        home = release.project_dir(self.root,self.sid,ver)
        home.mkdir(parents=True)
        synthetic(home/"mix.wav")
        studio.save(home/"config.json",dict(song=self.row["sha256"], pipeline=release.PIPELINE,
                    preset=dict(self.preset,version=model), config=self.cfg))
        studio.save(home/"quality.json",dict(audio=dict(frames=8*44100),outputs=[],
                    master_sha256=sha(home/"mix.wav"),settings_sha256=sha(home/"config.json")))
        return home

    def publish(self,ver):
        release.publish(self.root,self.db,self.row,ver)

    def test_rotation_and_model_isolation(self):
        old = self.draft('v001')
        self.publish('v001')
        self.draft('v002','mrzky')
        self.publish('v002')
        self.draft('v003')
        self.publish('v003')
        files = studio.read_json(old/'quality.json')['outputs']
        self.assertEqual(len(files),2)
        for f in files:
            self.assertTrue(f.startswith('99_archive/versions/S000001/v001/'))
            self.assertTrue((self.root/f).is_file())
        for model, ver in [('mrzky','v002'),('chaye741','v003')]:
            row = release.current(self.db,self.sid,model)
            self.assertEqual(row['version'],ver)
            release.outputs(self.root,row)
        audio = [p for p in (self.root/'05_output').rglob('*') if p.is_file()]
        self.assertEqual(len(audio),4)
        self.assertEqual({p.suffix for p in audio},{'.mp3','.flac'})
        self.assertEqual(release.render(self.root,self.db,self.row,self.cfg,self.preset),'v003')

    def test_changed_mix_is_not_published(self):
        home = self.draft('v001')
        (home/'mix.wav').write_bytes(b'changed')
        with self.assertRaises(ValueError):
            self.publish('v001')
        self.assertIsNone(release.current(self.db,self.sid,"chaye741"))

    def test_copy_is_bounded_and_audited(self):
        home = self.draft("v001")
        x = sf.read(home/"mix.wav", dtype="float32")[0]
        sf.write(home/"processed.wav",x,RATE,subtype="FLOAT")
        sf.write(home/"converted.wav",x.mean(1),RATE,subtype="FLOAT")
        sf.write(home/"backing.wav",np.zeros_like(x),RATE,subtype="FLOAT")
        studio.save(home/"mix.json",dict(frames=len(x),gain_db=0))
        studio.save(home/"pitch.json",dict(selected=dict(voice=0,backing=0)))
        f = np.repeat([220., 330., 220., 330.],200)
        for name in ("pitch_hz.npy", "f0_raw.npy"):
            np.save(home/name,f)
        args = (self.root,self.db,self.row,self.cfg,home,(400,580),"copy")
        with patch.object(studio,"prepare",return_value=home):
            for start in (None,200,410,750):
                with self.assertRaises(ValueError):
                    refine(*args,reference=start)
            ver = refine(*args,reference=0)
        self.assertEqual(ver,"v002")
        child = home.parent/ver
        y = sf.read(child/"mix.wav",dtype="float32")[0]
        np.testing.assert_array_equal(x[:4*RATE],y[:4*RATE])
        np.testing.assert_array_equal(x[580*441:],y[580*441:])
        self.assertFalse(np.array_equal(x,y))
        self.assertEqual(studio.read_json(child/"review.json")["baseline"],"v001")
        self.assertFalse(studio.read_json(child/"quality.json")["outputs"])
        for name in ("review.json","pitch_hz.npy"):
            old = (child/name).read_bytes()
            (child/name).write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError,"试听后文件已变动"):
                self.publish(ver)
            (child/name).write_bytes(old)
        self.assertFalse(any((self.root/"05_output").rglob("*.*")))
        with patch.object(studio,"prepare",return_value=home):
            for mode,source,shift in [("copy",0,1),("retake",None,0),("render",None,1),
                                      ("retake",0,6),("retake",0,4)]:
                with self.assertRaises(ValueError):
                    refine(*args[:-1],mode,reference=source,reference_shift=shift)
            with patch("refine.rerender",return_value=(x[:180*441].mean(1),
                       x[:180*441].copy(),{})) as render:
                retake = refine(*args[:-1],"retake",reference=0,reference_shift=1)
        self.assertEqual(render.call_args.args[5],(0,180))
        expected = f.copy()
        expected[400:580] = f[:180]*2**(1/12)
        np.testing.assert_allclose(np.load((home.parent/retake)/"pitch_hz.npy"),expected)
        np.testing.assert_array_equal(np.load(home/"pitch_hz.npy"),f)

    def test_publish_failure_rolls_back(self):
        old = self.draft("v001")
        self.publish("v001")
        fresh = self.draft("v002")
        before = studio.read_json(old/"quality.json")
        self.db.execute("CREATE TRIGGER fail BEFORE INSERT ON renders BEGIN SELECT RAISE(ABORT,'fail'); END")
        with self.assertRaises(sqlite3.IntegrityError):
            self.publish("v002")
        self.assertEqual(studio.read_json(old/"quality.json"),before)
        self.assertTrue(all((self.root/p).is_file() for p in before['outputs']))
        self.assertFalse(studio.read_json(fresh/"quality.json")['outputs'])
        self.assertEqual(release.current(self.db,self.sid,"chaye741")['version'],"v001")

    def test_batch_uses_inbox_only(self):
        self.song.rename(self.root/"original.wav")
        for rel in ('config.yaml','06_presets/voices/mambo.yaml'):
            (self.root/rel).parent.mkdir(parents=True,exist_ok=True)
            (self.root/rel).write_bytes((ROOT/rel).read_bytes())
        with patch.object(studio,'ROOT',self.root),patch.object(studio,'CACHE',self.root/'09_cache'),\
             patch.object(sys,'argv',['studio.py','batch']), patch.object(studio,'render') as render:
            self.assertEqual(studio.main(),0)
            render.assert_not_called()
            self.song.write_bytes((self.root/'original.wav').read_bytes())
            self.assertEqual(studio.main(),0)
            render.assert_called_once()
            self.assertEqual(render.call_args.args[4]['version'],'chaye741')

    def test_pitch_override(self):
        plans=[dict(voice=8,backing=-4),dict(voice=-4,backing=-4),dict(voice=0,backing=0)]
        self.assertEqual(choose(plans,{'key':-4}),plans[0])
        self.assertEqual(choose(plans,{'vocal_shift':-4}),plans[1])
        self.assertEqual(choose(plans,{'original_key':True}),plans[2])
        with self.assertRaises(ValueError):
            choose(plans,{'key':2})
