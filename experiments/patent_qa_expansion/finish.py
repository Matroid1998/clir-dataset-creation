"""Assemble the local release when the active generator completes."""

import fcntl
import json
import subprocess
import sys
from pathlib import Path

WORK = Path(__file__).resolve().parents[2] / "data/hf_export/patents-qa-4000/work"


def finish():
    scripts = Path(__file__).resolve().parent
    with (WORK / "finish.lock").open("a") as finisher:
        fcntl.flock(finisher, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with (WORK / "runner.lock").open("a") as runner:
            # Lock release signals completion or interruption without progress polling.
            fcntl.flock(runner, fcntl.LOCK_EX)
            from run_expansion import export, ledger

            db = ledger()
            count = db.execute("SELECT count(*) FROM attempts WHERE state='accepted'").fetchone()[0]
            export(db)
            db.close()
            subprocess.run([sys.executable, str(scripts / "release.py"), "audit"], check=True)
            if count == 2453:
                subprocess.run([sys.executable, str(scripts / "release.py"), "build"], check=True)
            receipt = {
                "verified_additions": count,
                "remaining": 2453 - count,
                "local_release_built": count == 2453,
            }
            result = WORK / "local_result.json"
            result.with_suffix(".tmp").write_text(json.dumps(receipt, indent=2) + "\n")
            result.with_suffix(".tmp").replace(result)


if __name__ == "__main__":
    finish()
