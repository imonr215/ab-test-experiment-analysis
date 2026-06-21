"""
run_all.py

Runs the full pipeline end to end, in the order a real experiment would
actually happen:
  1. Power analysis (pre-experiment design check)
  2. Generate the experiment dataset
  3. Analyze the experiment (balance check, primary/secondary metrics,
     subgroups, multiple-comparison correction)
  4. Peeking simulation (a methodology side-quest, independent of the data
     generated in step 2)

Run:
    python run_all.py
"""

import subprocess
import sys


def run(script):
    print(f"\n{'=' * 64}\nRunning {script}\n{'=' * 64}")
    result = subprocess.run([sys.executable, script])
    if result.returncode != 0:
        sys.exit(result.returncode)


if __name__ == "__main__":
    run("src/power_analysis.py")
    run("src/generate_data.py")
    run("src/analyze_experiment.py")
    run("src/peeking_simulation.py")
    print("\nPipeline complete. See figures/ and results/ for output.")
