import time
import argparse

import pandas as pd

from pathlib import Path

from src.pipeline import PlateVisionPipeline
from src.utils import decode_image


parser = argparse.ArgumentParser()

parser.add_argument("image")

parser.add_argument(
    "--runs",
    type=int,
    default=3
)

args = parser.parse_args()

image_path = Path(args.image)

image = decode_image(
    image_path.read_bytes()
)

print("Loading AI models...")

pipeline = PlateVisionPipeline()

print("Warming up...")

pipeline.process(
    image,
    mode="fast"
)

records = []

for mode in [
    "fast",
    "balanced",
    "thorough"
]:

    print(f"\nTesting {mode} mode")

    for run in range(args.runs):

        start = time.perf_counter()

        result = pipeline.process(
            image,
            mode=mode
        )

        elapsed = (
            time.perf_counter() - start
        ) * 1000

        records.append({
            "Mode": mode,
            "Run": run + 1,
            "Processing_ms": elapsed,
            "Detected": result["total_plates"],
            "Recognized": result["recognized_plates"],
            "Average_OCR_Confidence": (
                sum(
                    plate["ocr_confidence"]
                    for plate in result["plates"]
                ) / result["total_plates"] * 100
                if result["total_plates"]
                else 0
            )
        })

        print(
            f"Run {run + 1}: "
            f"{elapsed:.2f} ms"
        )

        for plate in result["plates"]:

            print(
                "Prediction:",
                plate["plate_number"],
                "| Confidence:",
                f"{plate['ocr_confidence']:.2%}"
            )

df = pd.DataFrame(records)

summary = df.groupby("Mode").agg(
    Average_Time_ms=("Processing_ms", "mean"),
    Minimum_Time_ms=("Processing_ms", "min"),
    Maximum_Time_ms=("Processing_ms", "max"),
    Average_Confidence=(
        "Average_OCR_Confidence",
        "mean"
    )
)

print("\n" + "=" * 55)
print("PLATEVISION AI - CPU BENCHMARK")
print("=" * 55)

print(summary.round(2).to_string())

Path("reports").mkdir(exist_ok=True)

df.to_csv(
    "reports/cpu_benchmark.csv",
    index=False
)

summary.to_csv(
    "reports/cpu_benchmark_summary.csv"
)

print("\nBenchmark completed!")