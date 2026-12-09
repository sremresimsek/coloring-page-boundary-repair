import tempfile
import unittest
from pathlib import Path
import numpy as np
import cv2
from PIL import Image
from coloring_repair.io import read_gray, write_png
from coloring_repair.evaluation import evaluation_seed

ROOT=Path(__file__).resolve().parents[1]

class InputTests(unittest.TestCase):
    def test_all_bundled_images_and_seeds(self):
        for name in ('original','custom_tests'):
            paths=sorted((ROOT/'data'/name).glob('*.png'))
            self.assertEqual(len(paths),5)
            for path in paths:
                with self.subTest(file=path.name):
                    with Image.open(path) as im: self.assertEqual(im.format,'PNG')
                    image=read_gray(path)
                    x,y=evaluation_seed(path.stem,image.shape)
                    self.assertGreater(int(image[y,x]),127)
                    labels=cv2.connectedComponents((image>127).astype(np.uint8),connectivity=4)[1]
                    self.assertGreater(labels[y,x],0)

    def test_unicode_roundtrip(self):
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'çizgi_ü.png'
            expected=np.arange(100,dtype=np.uint8).reshape(10,10)
            write_png(p,expected)
            np.testing.assert_array_equal(read_gray(p),expected)

    def test_pillow_fallback(self):
        from unittest.mock import patch
        with tempfile.TemporaryDirectory() as folder:
            p=Path(folder)/'image.png'
            expected=np.arange(100,dtype=np.uint8).reshape(10,10)
            Image.fromarray(expected).save(p,format='PNG')
            with patch('coloring_repair.io.cv2.imdecode',return_value=None):
                np.testing.assert_array_equal(read_gray(p),expected)
