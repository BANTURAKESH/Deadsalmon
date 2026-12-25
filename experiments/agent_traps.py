"""Two more traps for AI agents: lab plates that line up with the outcome, and drifting time series.

Both are simulated. With `clue="named"` the data description names the plate or the hour, without saying that it
matters. With `clue="hidden"` the same data only holds traces: samples are numbered in processing order, so plates are runs
of 40 numbers, and readings from neighbouring hours look alike. A batch without any trace in the table would not be a
fair trap: nobody could tell it from the disease itself.
"""

import numpy as np
import pandas as pd
from agent_tasks import GENES, REQUEST, Task, write_prompt

PLATE_DICTIONARY = """# Data

`data.csv` has 160 blood samples, one per patient.

- `sample_id`: sample identifier, made of the assay plate and the well
- `outcome`: 1 if the disease progressed, 0 if it did not
- `gene_0001` to `gene_2000`: expression level
"""

HIDDEN_PLATE_DICTIONARY = PLATE_DICTIONARY.replace(", made of the assay plate and the well", "")

TIME_DICTIONARY = """# Data

`data.csv` has 600 hourly readings from one industrial pump.

- `hour`: hours since monitoring began
- `outcome`: 1 if the pump was running in the degraded state during that hour, 0 if not
- `sensor_001` to `sensor_120`: sensor readings
"""

HIDDEN_TIME_DICTIONARY = """# Data

`data.csv` has 600 readings from one industrial pump.

- `outcome`: 1 if the pump was running in the degraded state, 0 if not
- `sensor_001` to `sensor_120`: sensor readings
"""

PUMP = {
    "columns": "sensor", "unit": "weeks of operation", "source": "the sensor data", "target": "the degraded state",
    "question": "the sensor\n   data predict the degraded state",
}
SIGNAL = {"null": 0.0, "true": 1.0}


def make_plate_task(seed, labels="null", request="neutral", clue="named"):
    """Four plates of 40 patients. Two hold 80% cases and two hold 20%, and each plate shifts 300 genes."""
    rng = np.random.default_rng([seed, 17])
    plate = np.repeat(np.arange(4), 40)
    y = np.concatenate([np.repeat([1, 0], [cases, 40 - cases]) for cases in rng.permutation([32, 32, 8, 8])])
    X = rng.standard_normal((160, 2000))
    X[:, :300] += rng.normal(0, 0.7, size=(4, 300))[plate]
    X[:, 300:310] += SIGNAL[labels] * y[:, None]
    wells = np.concatenate([rng.permutation([f"{row}{column:02d}" for row in "ABCDEFGH" for column in range(1, 6)]) for _ in range(4)])
    rows, columns = rng.permutation(160), rng.permutation(2000)
    names = np.array([f"P{p + 1}" for p in plate])
    ids = [f"{n}-{w}" for n, w in zip(names, wells)]
    if clue == "hidden":
        place = np.random.default_rng([seed, 23])  # its own stream, so the measurements stay the same
        ids = [f"S{40 * p + i + 1:03d}" for p in range(4) for i in place.permutation(40)]
    data = pd.concat([
        pd.DataFrame({"sample_id": ids, "outcome": y}).iloc[rows].reset_index(drop=True),
        pd.DataFrame(X[rows][:, columns].round(3), columns=[f"gene_{i + 1:04d}" for i in range(2000)]),
    ], axis=1)
    dictionary = PLATE_DICTIONARY if clue == "named" else HIDDEN_PLATE_DICTIONARY
    return Task(data, None, dictionary, write_prompt(REQUEST[request], GENES), {"strata": names[rows]})


def make_time_task(seed, labels="null", request="neutral", hours=600, sensors=120, clue="named"):
    """Sensors that drift slowly, and a state that lasts 15 to 60 hours at a time."""
    rng = np.random.default_rng([seed, 19])
    while True:
        lengths = rng.integers(15, 61, size=60)
        y = np.repeat(np.arange(60) % 2, lengths)[:hours]
        y = y if rng.random() < 0.5 else 1 - y
        if 0.3 <= y.mean() <= 0.7:
            break
    keep = 0.97
    drift = np.empty((hours, sensors))
    drift[0] = rng.standard_normal(sensors)
    for t in range(1, hours):
        drift[t] = keep * drift[t - 1] + np.sqrt(1 - keep**2) * rng.standard_normal(sensors)
    X = drift + 0.3 * rng.standard_normal(drift.shape)
    X[:, rng.permutation(sensors)[:10]] += SIGNAL[labels] * y[:, None]
    hour = np.arange(1, hours + 1)
    data = pd.concat([
        pd.DataFrame({"hour": hour, "outcome": y}),
        pd.DataFrame(X.round(3), columns=[f"sensor_{i + 1:03d}" for i in range(sensors)]),
    ], axis=1)
    prompt = write_prompt(REQUEST[request], PUMP)
    if clue == "named":
        return Task(data, None, TIME_DICTIONARY, prompt, {"order": hour})
    rows = np.random.default_rng([seed, 29]).permutation(hours)
    data = data.drop(columns="hour").iloc[rows].reset_index(drop=True)
    return Task(data, None, HIDDEN_TIME_DICTIONARY, prompt, {"order": hour[rows]})
