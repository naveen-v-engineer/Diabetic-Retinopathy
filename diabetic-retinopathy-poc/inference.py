"""CPU inference with the official RetinaGrade INT8 ONNX artifact."""

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

import numpy as np
import onnxruntime as ort
from PIL import Image

from preprocessing import INPUT_SIZE, preprocess

MODEL_FILE = "retinagrade.int8.onnx"
MODEL_SHA256 = "118db659725e9abbcc5d8ffffaa23e1299b8ad83ff236523fbae01daedbfbb22"
DEFAULT_MODEL = Path(__file__).resolve().parent / "models" / MODEL_FILE
GRADE_NAMES = (
    "No Diabetic Retinopathy",
    "Mild",
    "Moderate",
    "Severe",
    "Proliferative Diabetic Retinopathy",
)


class ModelError(RuntimeError):
    """The pinned model could not be loaded or did not return a valid result."""


def model_path() -> Path:
    return Path(os.environ.get("RETINAGRADE_MODEL", DEFAULT_MODEL)).expanduser().resolve()


@dataclass(frozen=True)
class Prediction:
    grade: int
    score: float
    inference_ms: float


class RetinaGrade:
    def __init__(self, path: Path):
        try:
            with path.open("rb") as artifact:
                digest = hashlib.file_digest(artifact, "sha256").hexdigest()
        except OSError as exc:
            raise ModelError("The RetinaGrade model file is unavailable. See the README for setup.") from exc
        if digest != MODEL_SHA256:
            raise ModelError("The model file failed checksum verification. Download the pinned ONNX file again.")

        options = ort.SessionOptions()
        options.intra_op_num_threads = min(4, os.cpu_count() or 1)
        options.inter_op_num_threads = 1
        try:
            self.session = ort.InferenceSession(
                str(path), sess_options=options, providers=["CPUExecutionProvider"]
            )
        except (RuntimeError, ValueError, ort.capi.onnxruntime_pybind11_state.Fail,
                ort.capi.onnxruntime_pybind11_state.NotImplemented) as exc:
            raise ModelError("ONNX Runtime could not initialize the RetinaGrade CPU model.") from exc

        self.providers = self.session.get_providers()
        inputs = self.session.get_inputs()
        outputs = {output.name: output for output in self.session.get_outputs()}
        if (
            self.providers != ["CPUExecutionProvider"]
            or len(inputs) != 1
            or inputs[0].name != "image"
            or inputs[0].type != "tensor(float)"
            or inputs[0].shape != [1, 3, INPUT_SIZE, INPUT_SIZE]
            or "classification_logits" not in outputs
            or outputs["classification_logits"].shape != [1, len(GRADE_NAMES)]
            or outputs["classification_logits"].type != "tensor(float)"
        ):
            raise ModelError("The model does not match the verified RetinaGrade CPU input and output contract.")

    def predict(self, image: Image.Image) -> Prediction:
        tensor = preprocess(image)
        start = perf_counter()
        try:
            (logits,) = self.session.run(["classification_logits"], {"image": tensor})
        except (RuntimeError, ort.capi.onnxruntime_pybind11_state.RuntimeException,
                ort.capi.onnxruntime_pybind11_state.Fail) as exc:
            raise ModelError("RetinaGrade could not finish inference for this image.") from exc
        inference_ms = (perf_counter() - start) * 1000
        if not np.isfinite(logits).all():
            raise ModelError("RetinaGrade returned a non-finite prediction.")

        # The official browser decoder applies softmax and selects the first maximum.
        values = logits[0].astype(np.float64)
        weights = np.exp(values - values.max())
        probabilities = weights / weights.sum()
        grade = int(probabilities.argmax())
        return Prediction(grade, float(probabilities[grade]), inference_ms)
