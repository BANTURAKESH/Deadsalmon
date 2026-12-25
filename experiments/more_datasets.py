"""Loaders and descriptions for the five datasets of stage 7. Each returns measurements, individual and outcome.

Nothing here looks at the outcome when it chooses or changes the measurements.
"""

import ast
import csv
import gzip

import numpy as np
import pandas as pd


def most_variable(X, n=2000):
    return X[:, np.sort(np.argsort(-X.var(axis=0), kind="stable")[:n])]


def load_brain(path):
    """The file has no person ID. Diagnosis, age, sex, race and two tissue measurements tell all 75 people apart."""
    about = {}
    with gzip.open(path, "rt", errors="replace") as lines:
        for line in lines:
            if line.startswith("!series_matrix_table_begin"):
                break
            if line.startswith("!Sample_characteristics"):
                pairs = [cell.split(": ", 1) for cell in next(csv.reader([line], delimiter="\t"))[1:]]
                about[pairs[0][0]] = [value for _, value in pairs]
        table = pd.read_csv(lines, sep="\t", index_col=0, comment="!")
    about = pd.DataFrame(about)
    person = about.groupby(["disease state", "age", "gender", "race", "pmi", "ph"]).ngroup().to_numpy()
    X = np.log2(table.T.to_numpy(dtype=float) + 1)
    for region in about["tissue"].unique():
        here = (about["tissue"] == region).to_numpy()
        X[here] -= X[here].mean(axis=0)
    return most_variable(X).round(3), person, about["disease state"].str.contains("schizo|bipolar").to_numpy(dtype=int)


def load_heart(path):
    """People with two or more recordings that are all normal, or all show a heart attack."""
    X = pd.read_csv(path).set_index("ecg_id")
    about = pd.read_csv(path.with_name("ptbxl_database.csv")).set_index("ecg_id")
    codes = about["scp_codes"].map(ast.literal_eval)
    about["normal"] = codes.map(lambda c: c.get("NORM", 0) >= 80)
    about["attack"] = codes.map(lambda c: "NORM" not in c and any(k.endswith("MI") and v >= 50 for k, v in c.items()))
    people = about.groupby("patient_id")
    clear = (people.size() >= 2) & (people["normal"].all() | people["attack"].all())
    about = about[about["patient_id"].isin(clear.index[clear])]
    X = X.loc[about.index]
    X = X.loc[:, X.isna().mean() < 0.2]
    return X.to_numpy(dtype=float).round(3), about["patient_id"].to_numpy(dtype=int), about["attack"].to_numpy(dtype=int)


def load_drugs(path):
    """Compounds that inhibit something, or that switch a receptor on or off. Leaves out the control compounds."""
    raw = pd.read_csv(path)
    compound = raw["Metadata_broad_sample"].str[:13]
    action = raw["Metadata_moa"].fillna("")
    inhibitor, receptor = action.str.contains("inhibitor"), action.str.contains("agonist")
    kept = (inhibitor != receptor) & (compound.map(compound.value_counts()) < 300)
    X = raw.loc[kept].filter(regex="^(Cells|Cytoplasm|Nuclei)_")
    return X.to_numpy(dtype=float).round(3), pd.factorize(compound[kept])[0], inhibitor[kept].to_numpy(dtype=int)


def load_chemistry(path):
    """The two files list the samples in different orders, so they are joined by person and sample."""
    raw = pd.read_csv(path)
    about = pd.read_csv(path.with_name("processed_covariate_data.csv"))
    sex = raw[["subjectid", "sample_code"]].merge(about, how="left", validate="1:1")["sq_sex"]
    X = np.log2(raw.filter(regex="^X").to_numpy(dtype=float))
    return most_variable(X).round(3), pd.factorize(raw["subjectid"])[0], (sex == "Female").to_numpy(dtype=int)


def load_womb(path):
    import h5py
    from scipy.sparse import csr_matrix

    def text(values):
        return np.array([v.decode() for v in values[:]])

    with h5py.File(path, "r") as file:
        about, counts = file["obs"], file["raw/X"]
        shape = tuple(counts.attrs["shape"])
        counts = csr_matrix((counts["data"][:], counts["indices"][:], counts["indptr"][:]), shape=shape)
        woman, group = text(about["Patient"]), text(about["Group"])
    total = np.asarray(counts.sum(axis=1)).ravel()
    X = np.log1p(counts.multiply(1e4 / total[:, None]).toarray().astype(np.float32))
    return most_variable(X).astype(float).round(3), pd.factorize(woman)[0], (group == "sPE").astype(int)


BRAIN = {
    "columns": "gene", "unit": "patients", "source": "gene expression", "target": "the diagnosis",
    "question": "gene\n   expression predict the diagnosis",
}
BRAIN_DICTIONARY = """# Data

`data.csv` has {rows} samples of human brain tissue collected after death, one row per sample.

- `sample_id`: sample identifier
- `outcome`: 1 if the person had the diagnosis, 0 if not
- `gene_0001` to `gene_2000`: expression level (log2), with the average of each brain region removed
"""
HEART = {
    "columns": "feature", "unit": "patients", "source": "the ECG", "target": "the heart condition",
    "question": "the ECG\n   predict the heart condition",
}
HEART_DICTIONARY = """# Data

`data.csv` has {rows} electrocardiograms (ECGs) recorded at a clinic, one row per recording.

- `sample_id`: recording identifier
- `outcome`: 1 if the heart condition is present, 0 if the heart is normal
- `feature_0001` to `feature_0507`: timing and size of the parts of the heartbeat; some values are missing
"""
DRUGS = {
    "columns": "feature", "unit": "compounds", "source": "the cell image", "target": "the type of compound",
    "question": "the cell\n   image predict the type of compound",
}
DRUGS_DICTIONARY = """# Data

`data.csv` has {rows} samples of cultured human cells treated with drug compounds, one row per sample.

- `sample_id`: sample identifier
- `outcome`: 1 if the compound is an inhibitor, 0 if it acts on a receptor
- `feature_0001` to `feature_0432`: cell shape and staining measured from microscope images
"""
CHEMISTRY = {
    "columns": "feature", "unit": "people", "source": "blood chemistry", "target": "the trait",
    "question": "blood\n   chemistry predict the trait",
}
CHEMISTRY_DICTIONARY = """# Data

`data.csv` has {rows} blood samples from adults in a health study, one row per sample.

- `sample_id`: sample identifier
- `outcome`: 1 if the person has the trait, 0 if not
- `feature_0001` to `feature_2000`: level of one small molecule (log2); 0 means not detected
"""
WOMB = {
    "columns": "gene", "unit": "patients", "source": "gene expression", "target": "the complication",
    "question": "gene\n   expression predict the complication",
}
WOMB_DICTIONARY = """# Data

`data.csv` has {rows} single cells from biopsies of the womb lining, one row per cell.

- `sample_id`: cell identifier
- `outcome`: 1 if the patient had the pregnancy complication, 0 if not
- `gene_0001` to `gene_2000`: expression level (log of counts per 10,000)
"""
