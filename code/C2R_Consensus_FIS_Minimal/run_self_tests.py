from __future__ import annotations

import subprocess
import sys
from pathlib import Path


CODE_DIR = Path(__file__).resolve().parent
SCRIPTS = (
    "consensus_config.py",
    "consensus_augment.py",
    "consensus_sampler.py",
    "consensus_losses.py",
    "consensus_train.py",
)


def main() -> None:
    for script in SCRIPTS:
        print(f"\n===== {script} self-test =====", flush=True)
        subprocess.run(
            [sys.executable, str(CODE_DIR / script), "self-test"],
            check=True,
            cwd=CODE_DIR,
        )
    print("\nAll C2R-Consensus-FIS self-tests passed.", flush=True)


if __name__ == "__main__":
    main()

