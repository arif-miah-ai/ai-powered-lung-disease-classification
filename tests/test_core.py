import io
import unittest
from pathlib import Path
import numpy as np
from PIL import Image
from core.config import read_metadata, MAX_BYTES
from core.images import validate_image, InvalidImage
from core.probabilities import calibrate, build_prediction

def image_bytes(fmt="PNG",size=(40,40)):
    buf=io.BytesIO()
    Image.new("RGB",size,"gray").save(buf,format=fmt)
    return buf.getvalue()

class CoreTests(unittest.TestCase):
    def test_png(self):
        self.assertEqual(validate_image(image_bytes()),{"format":"PNG","width":40,"height":40})
    def test_jpeg(self):
        self.assertEqual(validate_image(image_bytes("JPEG"))["format"],"JPEG")
    def test_reject_bad_bytes(self):
        with self.assertRaises(InvalidImage): validate_image(b"not an image")
    def test_reject_empty(self):
        with self.assertRaises(InvalidImage): validate_image(b"")
    def test_reject_other_format(self):
        with self.assertRaises(InvalidImage): validate_image(image_bytes("GIF"))
    def test_reject_oversized_bytes(self):
        with self.assertRaises(InvalidImage): validate_image(b"a"*(MAX_BYTES+1))
    def test_reject_large_dimensions(self):
        # Make a low-memory large grayscale PNG whose header exceeds the limit.
        buf=io.BytesIO()
        Image.new("1",(4500,4500)).save(buf,format="PNG")
        with self.assertRaises(InvalidImage): validate_image(buf.getvalue())
    def test_temperature(self):
        p=calibrate([.1,.2,.6,.1],1)
        np.testing.assert_allclose(p,[.1,.2,.6,.1])
    def test_invalid_probs(self):
        for p in [[.5,.5,float("nan"),0],[-.1,.5,.4,.2],[.2,.3,.4,.5]]:
            with self.assertRaises(ValueError): calibrate(p,1)
    def test_bad_temperature(self):
        with self.assertRaises(ValueError): calibrate([.4,.6],0)
    def test_label_order_and_review(self):
        meta=read_metadata()
        res=build_prediction([.24,.26,.25,.25],meta)
        self.assertEqual(res["predicted_dataset_label"],"Lung Opacity")
        self.assertTrue(res["review_required"])
        self.assertAlmostEqual(sum(res["probabilities"].values()),1.0)
    def test_high_score(self):
        res=build_prediction([.05,.05,.86,.04],read_metadata())
        self.assertEqual(res["predicted_dataset_label"],"Normal")
        self.assertFalse(res["review_required"])
