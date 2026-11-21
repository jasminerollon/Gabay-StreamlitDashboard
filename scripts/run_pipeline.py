"""Run from the repo root:  python -m scripts.run_pipeline"""
import subprocess
import sys

STEPS = ["src.data.splits", "src.features.wealth_index", "src.features.digital_index"]

for step in STEPS:
    print(f"\n=== {step} ===")
    subprocess.run([sys.executable, "-m", step], check=True)