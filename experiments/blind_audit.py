"""Repeat the audit of every saved no-signal script without the true IDs. Rules J and K are in PROTOCOL.md.

    python experiments/blind_audit.py            # run what is missing, then judge
    python experiments/blind_audit.py summary    # judge the saved results

Add `stage7` to do the same for the 50 scripts of stage 7 that had no ID. That was not planned, so no rule covers it.
`stage7 womb` repeats the ten womb scripts, the only ones where version 0.1.0 guesses other groups than 0.0.1 did.
"""

import json
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

sys.path[:0] = [str(Path(__file__).resolve().parents[1] / "src"), str(Path(__file__).resolve().parent)]

from agent_checks import NO_SIGNAL_HIDDEN  # noqa: E402
from agent_pilot import MATERIAL, NEW_NULL, RESULTS, build_task, is_material, load_rows  # noqa: E402

from deadsalmon.agents import ReplayError, replay_audit  # noqa: E402

SAVED = RESULTS.parent / "blind_audit.json"
SAVED_STAGE7 = RESULTS.parent / "blind_audit_stage7.json"
SAVED_WOMB = RESULTS.parent / "blind_audit_stage7_womb_0.1.0.json"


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
    kinds, file = (NEW_NULL, SAVED_STAGE7) if "stage7" in sys.argv else (NO_SIGNAL_HIDDEN, SAVED)
    rows = [r for r in load_rows() if r["kind"] in kinds and r["inflation"] is not None]
    if "womb" in sys.argv:
        rows, file = [r for r in rows if "womb" in r["run_id"]], SAVED_WOMB
    saved = json.loads(file.read_text()) if file.exists() else {}
    if "summary" not in sys.argv:
        # Processes, not threads: on macOS, starting a script while another thread does linear algebra can hang.
        with ProcessPoolExecutor(5) as pool:
            for job in as_completed([pool.submit(blind_audit, r) for r in rows if r["run_id"] not in saved]):
                saved.update([job.result()])
                file.write_text(json.dumps(saved, indent=1, sort_keys=True))
    judged = judge_blind(rows, saved)
    if file != SAVED:
        judged.pop("rules")
    print(json.dumps(judged, indent=1))


if __name__ == "__main__":
    main()
