# Diabetic Retinopathy Detection System

A local Streamlit proof of concept that runs the pretrained RetinaGrade Dual-SwinOrd model with ONNX Runtime's CPU provider. It accepts JPG, JPEG, and PNG fundus photos and displays the predicted grade, severity, softmax score, CPU inference time, and an educational explanation.

**For academic use only. This application is not a medical diagnosis tool.** Use the bundled public IDRiD photographs for demonstrations.

## Set up on Windows

Use 64-bit Python 3.12 and the Microsoft Visual C++ runtime required by ONNX Runtime. The proof of concept was tested with Python 3.12.10. [ONNX Runtime installation requirements](https://onnxruntime.ai/docs/install/)

From the `diabetic-retinopathy-poc` directory, run these commands in PowerShell.

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
curl.exe --fail --location --output models/retinagrade.int8.onnx "https://media.githubusercontent.com/media/Mohamedtarek00212/RetinaGrade/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/frontend/public/models/retinagrade.int8.onnx"
Get-FileHash models/retinagrade.int8.onnx -Algorithm SHA256
```

The SHA-256 must equal `118db659725e9abbcc5d8ffffaa23e1299b8ad83ff236523fbae01daedbfbb22`. The model is 55,374,933 bytes and is fetched directly from the upstream repository. The app verifies the hash when it loads the model. Set `RETINAGRADE_MODEL` to an absolute file path to use a verified copy stored elsewhere. [Pinned LFS artifact](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/frontend/public/models/retinagrade.int8.onnx)

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

Open [the local Streamlit app](http://127.0.0.1:8501). Choose a photo from `test_images`, then select **Analyze Image**. The model loads on the first analysis and is reused during the session. The app processes images in memory on the local machine. Uploads are limited to 20 MB and 25 megapixels.

## Reproduce the tests

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
.\.venv\Scripts\python.exe -m tests.benchmark
```

To include process working-set measurements, first install `psutil==7.2.2` with the same Python environment. The benchmark prints one row per sample and logs timings to standard error. The genuine prediction UI test is skipped if the ONNX file is absent. [IDRiD sample provenance and attribution](test_images/README.md)

The RetinaGrade repository publishes its project under MIT. The published APTOS data terms restrict use of the competition data, and paid delivery using the trained weights has not been cleared. The [PoC report](POC_REPORT.md) documents the licence findings, genuine predictions, and feasibility decision. [RetinaGrade licence](https://github.com/Mohamedtarek00212/RetinaGrade/blob/fa5bb8a8e0ab2fa0c3f5ee2ab5c287111c60f646/LICENSE) [APTOS rules](https://www.kaggle.com/c/aptos2019-blindness-detection/rules)
