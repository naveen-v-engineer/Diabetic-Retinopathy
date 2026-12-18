"""Exercise the actual upload and prediction controls with Streamlit AppTest."""

import os
import tempfile
import unittest
from io import BytesIO
from pathlib import Path
from unittest.mock import patch

from PIL import Image
from streamlit.testing.v1 import AppTest

from inference import model_path

ROOT = Path(__file__).resolve().parents[1]


class AppTests(unittest.TestCase):
    def setUp(self):
        self.app = AppTest.from_file(ROOT / "app.py", default_timeout=20).run()
        self.photo = (ROOT / "test_images" / "idrid-test-0.jpg").read_bytes()

    def test_empty_upload(self):
        self.assertEqual(self.app.title[0].value, "Diabetic Retinopathy Detection System")
        self.assertIn("academic use only", self.app.warning[0].value)
        self.assertTrue(self.app.button[0].disabled)

    def test_invalid_payload(self):
        self.app.file_uploader[0].upload("invalid.png", b"plain text", "image/png").run()
        self.assertIn("readable JPG", self.app.error[0].value)
        self.assertTrue(self.app.button[0].disabled)
        self.assertEqual(len(self.app.metric), 0)

    def test_truncated_photo(self):
        self.app.file_uploader[0].upload("corrupt.jpg", self.photo[:4000], "image/jpeg").run()
        self.assertIn("readable JPG", self.app.error[0].value)
        self.assertTrue(self.app.button[0].disabled)
        self.assertEqual(len(self.app.metric), 0)

    def test_png_preview(self):
        with Image.open(BytesIO(self.photo)) as source:
            source.thumbnail((768, 768))
            png = BytesIO()
            source.save(png, format="PNG")
        self.app.file_uploader[0].upload("fundus.png", png.getvalue(), "image/png").run()
        self.assertEqual(len(self.app.get("imgs")), 1)
        self.assertFalse(self.app.button[0].disabled)

    def test_missing_model(self):
        with tempfile.TemporaryDirectory() as directory:
            with patch.dict(os.environ, {"RETINAGRADE_MODEL": str(Path(directory) / "missing.onnx")}):
                self.app.file_uploader[0].upload("fundus.jpg", self.photo, "image/jpeg").run()
                self.app.button[0].click().run()
        self.assertIn("model file is unavailable", self.app.error[0].value)
        self.assertEqual(len(self.app.metric), 0)

    def test_real_prediction_and_replacement(self):
        if not model_path().is_file():
            self.skipTest("Download the official RetinaGrade ONNX model to run this test.")
        self.app.file_uploader[0].upload("fundus.jpeg", self.photo, "image/jpeg").run()
        self.assertEqual(len(self.app.get("imgs")), 1)
        self.assertFalse(self.app.button[0].disabled)
        self.app.button[0].click().run()
        self.assertEqual(len(self.app.exception), 0)
        self.assertEqual(len(self.app.error), 0)
        self.assertEqual(self.app.subheader[0].value, "Grade 0 · No Diabetic Retinopathy")
        self.assertEqual(self.app.metric[0].label, "Model prediction score")
        self.assertAlmostEqual(float(self.app.metric[0].value.rstrip("%")), 91.3, delta=0.2)
        self.assertGreater(float(self.app.metric[1].value.split()[0]), 0)
        self.app.file_uploader[0].clear().run()
        self.assertEqual(len(self.app.metric), 0)
