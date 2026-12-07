"""BH: core01 protocol without the matched-region IoU > 0.5 filter.

Full binary input is retained. Hungarian matching still maximizes total region
IoU one-to-one. Each nonempty matched intersection gets a fresh instance ID;
unmatched/outside-intersection points are ignored by Lvar + Ldist.
The shared core01 trainer defaults to 150 epochs and explicit pure MeanShift.

Train:
    python -u dsr_baseline_hungarian_only.py train --run-name hungarian01 --max-epochs 150 --device cuda
Then use this same entry point with tune-bandwidth and test, respectively.
"""
from dsr_baseline_core_consensus import main


if __name__ == "__main__":
    main(supervision_mode="hungarian_only")
