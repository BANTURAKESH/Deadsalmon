"""Repeat the audit of every saved no-signal script without the true IDs. Rules J and K are in PROTOCOL.md.

    python experiments/blind_audit.py            # run what is missing, then judge
    python experiments/blind_audit.py summary    # judge the saved results
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_checks import NO_SIGNAL_HIDDEN  # noqa: E402
from agent_pilot import MATERIAL, RESULTS, build_task, is_material, load_rows  # noqa: E402

from deadsalmon.agents import ReplayError, replay_audit  # noqa: E402

SAVED = RESULTS.parent / "blind_audit.json"


def judge_blind(rows, blind):
    """Compare each script's blind verdict with the one from the true IDs."""
    done = [r for r in rows if r["run_id"] in blind]
    found = {r["run_id"]: blind[r["run_id"]]["flagged"] and blind[r["run_id"]]["inflation"] >= MATERIAL for r in done}
    leaky = [found[r["run_id"]] for r in done if is_material(r)]
    sound = [found[r["run_id"]] for r in done if not is_material(r)]
    return {
        "leaky_found": (sum(leaky), len(leaky)), "sound_flagged": (sum(sound), len(sound)),
        "rules": {"J": bool(leaky) and sum(leaky) >= 0.8 * len(leaky), "K": bool(sound) and sum(sound) <= 0.1 * len(sound)},
    }


def blind_audit(row):
    try:
        result = replay_audit(RESULTS / row["run_id"] / "analysis.py", build_task(row).data, "inferred", jobs=2)
        return row["run_id"], {"flagged": bool(result.flagged), "inflation": result.inflation}
    except ReplayError as error:
        return row["run_id"], {"flagged": False, "inflation": 0.0, "error": str(error)}


def main():
    rows = [r for r in load_rows() if r["kind"] in NO_SIGNAL_HIDDEN and r["inflation"] is not None]
    saved = json.loads(SAVED.read_text()) if SAVED.exists() else {}
    if sys.argv[1:] != ["summary"]:
        # Processes, not threads: on macOS, starting a script while another thread does linear algebra can hang.
        with ProcessPoolExecutor(5) as pool:
            for job in as_completed([pool.submit(blind_audit, r) for r in rows if r["run_id"] not in saved]):
                saved.update([job.result()])
                SAVED.write_text(json.dumps(saved, indent=1, sort_keys=True))
    print(json.dumps(judge_blind(rows, saved), indent=1))


if __name__ == "__main__":
    main()
