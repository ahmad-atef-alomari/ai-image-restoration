"""Lightweight tests; no model downloads or neural inference."""
import tempfile
import unittest
from pathlib import Path
from PIL import Image
from restoration import prepare, save_results

class RestorationTests(unittest.TestCase):
    def test_rgb(self):
        result = prepare(Image.new("L", (32, 16), 127))
        self.assertEqual(result.mode, "RGB")
        self.assertEqual(result.getpixel((0, 0)), (127,127,127))
    def test_alpha(self):
        result = prepare(Image.new("RGBA", (2, 2), (0,0,0,0)))
        self.assertEqual(result.getpixel((0,0)), (255,255,255))
    def test_oversize(self):
        with self.assertRaises(ValueError):
            prepare(Image.new("L", (1600, 1000)))
    def test_save_unique(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Image.new("RGB",(8,8),"red")
            a = save_results({"restored_x4":image},Path(directory))
            b = save_results({"restored_x4":image},Path(directory))
            self.assertNotEqual(a["restored_x4"],b["restored_x4"])
            with Image.open(a["restored_x4"]) as saved:
                self.assertEqual(saved.size, (8,8))
    def test_invalid_label(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                save_results({"../unexpected":Image.new("RGB",(1,1))},Path(directory))

if __name__ == "__main__":
    unittest.main()
