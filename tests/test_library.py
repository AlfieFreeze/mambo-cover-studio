import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import studio
import engine
from selftest import synthetic


class LibraryTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory(dir=engine.CACHE)
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.db = studio.initialize(self.root)
        self.addCleanup(self.db.close)
        self.source = self.root / "00_inbox/示例 (音乐) #1.wav"
        synthetic(self.source)

    def test_duplicate_and_lyrics(self):
        self.source.with_suffix(".lrc").write_text("[00:00]demo", "utf-8")
        first = studio.ingest(self.root, self.db, self.source)
        self.assertEqual(first, "S000001")
        self.assertTrue(self.source.is_file())
        self.assertTrue((self.root / "01_library" / first / "lyrics.lrc").is_file())
        other = self.source.with_name("another.wav")
        self.source.rename(other)
        self.assertEqual(studio.ingest(self.root, self.db, other), first)
        self.assertEqual(self.db.execute("select count(*) from songs").fetchone()[0], 1)

    def test_bad_audio(self):
        bad = self.source.with_name("bad.mp3")
        bad.write_bytes(b"invalid")
        with self.assertRaises((ValueError, RuntimeError)):
            studio.ingest(self.root, self.db, bad)
        self.assertEqual(self.db.execute("select count(*) from songs").fetchone()[0], 0)

    def test_corrupt_original(self):
        studio.ingest(self.root, self.db, self.source)
        song = self.db.execute("select * from songs").fetchone()
        (self.root / song["original"]).write_bytes(b"invalid")
        with self.assertRaises(ValueError):
            studio.prepare(self.root, song)

    def test_check_model_before_use(self):
        with patch.dict(engine.SUMS, {engine.DEMUCS: "0000"}):
            with self.assertRaises(ValueError):
                engine.checked(engine.DEMUCS)

    def test_interrupted_separation(self):
        studio.ingest(self.root, self.db, self.source)
        song = self.db.execute("select * from songs").fetchone()
        with patch.object(studio, "separate", side_effect=RuntimeError("test")):
            with self.assertRaises(RuntimeError):
                studio.prepare(self.root, song)
        self.assertFalse((self.root / "03_stems" / song["id"]).exists())
