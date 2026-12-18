"""Run the real CPU model against the bundled IDRiD samples."""

import csv
import statistics
import sys
from pathlib import Path
from time import perf_counter

from inference import RetinaGrade, model_path
from preprocessing import decode_image

SAMPLES = Path(__file__).resolve().parents[1] / "test_images"


def main():
    try:
        import psutil
    except ImportError:
        process = None
    else:
        process = psutil.Process()

    if process:
        print(f"Working set before model load {process.memory_info().rss / 2**20:.1f} MiB", file=sys.stderr)
    start = perf_counter()
    model = RetinaGrade(model_path())
    print(f"Model load including SHA-256 {(perf_counter() - start) * 1000:.1f} ms", file=sys.stderr)
    print(f"Providers {model.providers}", file=sys.stderr)
    if process:
        print(f"Working set after model load {process.memory_info().rss / 2**20:.1f} MiB", file=sys.stderr)

    writer = csv.writer(sys.stdout, lineterminator="\n")
    writer.writerow(("file", "expected_grade", "predicted_grade", "score", "match", "inference_ms", "total_ms"))
    times = []
    totals = []
    with (SAMPLES / "labels.csv").open(newline="", encoding="utf-8") as manifest:
        for row in csv.DictReader(manifest):
            start = perf_counter()
            image = decode_image((SAMPLES / row["file"]).read_bytes())
            result = model.predict(image)
            elapsed = (perf_counter() - start) * 1000
            times.append(result.inference_ms)
            totals.append(elapsed)
            writer.writerow((
                row["file"], row["expected_grade"], result.grade, f"{result.score:.6f}",
                result.grade == int(row["expected_grade"]), f"{result.inference_ms:.1f}", f"{elapsed:.1f}",
            ))

    print(f"Inference median {statistics.median(times):.1f} ms, range {min(times):.1f}–{max(times):.1f} ms", file=sys.stderr)
    print(f"Total median {statistics.median(totals):.1f} ms, range {min(totals):.1f}–{max(totals):.1f} ms", file=sys.stderr)
    if process:
        memory = process.memory_info()
        print(f"Working set after batch {memory.rss / 2**20:.1f} MiB", file=sys.stderr)
        if hasattr(memory, "peak_wset"):
            print(f"Peak process working set {memory.peak_wset / 2**20:.1f} MiB", file=sys.stderr)


if __name__ == "__main__":
    main()
