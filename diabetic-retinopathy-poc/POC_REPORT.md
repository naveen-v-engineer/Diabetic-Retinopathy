# PoC report

**Verdict — PARTIAL PASS.** RetinaGrade runs on the tested office laptop using only the ONNX Runtime CPU provider. The Streamlit workflow returned a genuine result, and every severity grade was exercised in the standalone benchmark. Three of ten IDRiD samples were undergraded. The prototype supports an academic demonstration. Paid delivery with these weights remains unconfirmed, and the sample results cannot establish clinical reliability.

## Model and rights verification

| Item | Verified finding |
| --- | --- |
| Model | RetinaGrade INT8 ONNX, the RetinaGrade-EG team's reproduction of Dual-SwinOrd |
| Source | [Publisher repository](https://github.com/Mohamedtarek00212/RetinaGrade/tree/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646) |
| Weights | The pinned Git LFS artifact was downloaded from GitHub and matched its published SHA-256. The separate training checkpoint is linked in the upstream v0.1.0 release and was unnecessary for this PoC. |
| Size | 55,374,933 bytes (52.81 MiB) |
| SHA-256 | `118db659725e9abbcc5d8ffffaa23e1299b8ad83ff236523fbae01daedbfbb22` |
| Graph | ONNX IR 10, default opset 18 |
| CPU execution | ONNX Runtime 1.24.4 loaded the graph with only `CPUExecutionProvider`. The app supplied up to four intra-op CPU threads and one inter-op thread. |

The pinned repository publishes the project under MIT, and the ONNX artifact is tracked in that repository. MIT permits charging for copies of covered material and requires retaining the copyright and permission notice. The upstream notice is included in `models/RETINAGRADE-LICENSE.txt`. APTOS independently restricts use and redistribution of its competition data. The public sources reviewed did not establish whether separate terms affect paid delivery of the derived weights. The commercial rights decision for this artifact remains open. The project includes download instructions and no model binary or APTOS images. [Upstream licence](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/LICENSE) [Model Git LFS pointer](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/frontend/public/models/retinagrade.int8.onnx) [APTOS competition rules](https://www.kaggle.com/c/aptos2019-blindness-detection/rules)

## Implemented model contract

- The graph accepts `image`, a float32 RGB tensor of shape `[1, 3, 512, 512]` in NCHW order. The implementation follows the publisher's deterministic Python evaluation transform. It thresholds a 5×5 median-filtered grayscale image at intensity 10, crops to the largest 8-connected region's bounding box if the box retains at least 10% of the frame, masks outside the centered inscribed circle, and resizes to 512×512. OpenCV supplies the upstream geometric operations and uses area interpolation when downsampling and linear interpolation otherwise. This configuration has CLAHE and illumination correction disabled. Pillow supplies upload validation and decoding. The app rejects blank or nearly black inputs with no visible region. [Data configuration](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/configs/data.yaml) [Upstream geometric transforms](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/src/data/preprocessing/geometry.py)
- Each RGB pixel is divided by 255, then normalized by subtracting the published RGB mean `[0.3858112836164846, 0.2040913117643135, 0.06115751019223669]` and dividing by RGB standard deviation `[0.2949677943634556, 0.16129463634063174, 0.07802564237306733]`. [Publisher normalization statistics](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/configs/normalization_stats.json)
- Runtime inspection confirmed three float32 graph outputs. `classification_logits` has shape `[1, 5]`, `ordinal_logits` has shape `[1, 4]`, and `activation_map` has shape `[1, 1, 16, 16]`. The UI applies softmax to the classification logits, displays the first maximum as the grade, and shows that class's softmax score. In upstream inference the ordinal logits are passed through sigmoid for a separate view and do not alter class selection. The activation map and ordinal scores are outside the PoC UI scope. [Upstream ONNX decoder](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/frontend/src/inference/model.ts)
- The source orders classes 0 through 4 as no DR, mild DR, moderate DR, severe DR, and proliferative DR. The UI uses the equivalent requested labels. Educational descriptions follow the American Academy of Ophthalmology grade definitions. [Grade mapping](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/configs/data.yaml) [AAO severity descriptions](https://www.aao.org/young-ophthalmologists/yo-info/article/how-to-classify-diabetic-eye)

## Actual sample results

Two examples per labelled grade were selected before inference from the public CC BY 4.0 IDRiD test split. Sample numbers refer to zero-based rows of the dataset mirror. [Sample provenance](test_images/README.md)

| IDRiD test row | Expected | Predicted | Model score | Matched label | ONNX time |
| ---: | ---: | ---: | ---: | :--- | ---: |
| 0 | 0 | 0 | 91.27% | Yes | 349.1 ms |
| 1 | 0 | 0 | 90.69% | Yes | 349.4 ms |
| 34 | 1 | 0 | 92.35% | No | 338.8 ms |
| 35 | 1 | 1 | 94.92% | Yes | 285.3 ms |
| 39 | 2 | 2 | 81.15% | Yes | 284.3 ms |
| 40 | 2 | 2 | 89.03% | Yes | 336.1 ms |
| 71 | 3 | 3 | 76.80% | Yes | 305.1 ms |
| 72 | 3 | 2 | 82.27% | No | 314.2 ms |
| 90 | 4 | 3 | 98.08% | No | 308.9 ms |
| 91 | 4 | 4 | 42.10% | Yes | 284.8 ms |

Seven predictions matched their dataset labels. A grade 4 photograph was classified as grade 3 with a 98.08% model score, illustrating that a high score can accompany an incorrect grade. These ten images were a functional smoke test and give no estimate of overall model accuracy or clinical performance.

## Laptop measurements

Windows x64 build 26300, Intel Core i5-1235U, 12 logical CPUs, 15.65 GiB of reported RAM, Python 3.12.10. Measurements came from a standalone Python process with a single CPU session and ten sequential images.

| Measure | Observed |
| --- | ---: |
| Model load, including SHA-256 verification and session creation | 238.1 ms |
| Median ONNX inference time | 311.6 ms |
| ONNX inference range | 284.3–349.4 ms |
| Median from reading an image through decoding, preprocessing, and prediction | 550.7 ms |
| Full per-image time range | 500.6–612.1 ms |
| Process working set before model load | 57.7 MiB |
| Process working set after model load | 125.6 MiB |
| Process working set after the batch | 663.0 MiB |
| Peak process working set | 803.4 MiB |

ONNX timing measures `session.run` and includes the first inference after initialization. These working-set figures include Python, image processing, and the inference runtime. Streamlit and browser memory are outside the benchmark.

## Functional verification

Streamlit served its local page with HTTP 200 and its health endpoint returned `ok`. All six Streamlit AppTest cases passed. They exercised the actual upload widgets, preview, analyze button, and prediction display, including corrupt JPEG rejection, invalid bytes disguised as PNG, a valid PNG preview, the missing-model error, and result clearing after an upload is removed.

## Limitations and costs

- Training used APTOS images. IDRiD camera and population differences may affect predictions. The prototype uses published software preprocessing and omits the separate browser-specific quality and sharpness checks. A photo that decodes successfully may still be unsuitable for this model.
- The app does not assess diabetic macular edema or validate the retinal field. A softmax score describes model preference across the five classes.
- **Actual additional expenses were ₹0** for the prototype run. It used an existing laptop, free libraries, publicly available downloads, and local execution. No additional service, API, GPU, or hardware was purchased.

## Installation and execution

Install 64-bit Python 3.12, the Windows Visual C++ runtime required by ONNX Runtime, and the packages in `requirements.txt`. Verify the official model checksum, then run Streamlit on loopback. [Installation, download, and test commands](README.md)
