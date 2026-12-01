"""
common.py - one place for everything the experiments share.

Paths, column groups, labels, seeds and the one Random Forest recipe live here, so every
script uses the same definitions. Paths are found from this file's location, so the project
runs from any folder on Windows, Linux or macOS (Python 3.9+).

Two switches, set by run_all.py through environment variables:
  WSN_QUICK=1          quick check: every dataset is cut to a small stratified sample, so the whole
                       project runs in a few minutes. Numbers from a quick check are NOT results.
  WSN_RESULTS_DIR=...  write results somewhere else (used by --check and --verify, so the real
                       results/ folder is never overwritten by a test run)
"""
import json
import os
from pathlib import Path

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

# ---- folders -----------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parent.parent   # the project folder (one level above code/)
DATA = ROOT / "data"                            # the datasets
QUICK = os.environ.get("WSN_QUICK") == "1"     # True during "python run_all.py --check"
QUICK_ROWS = 20000                              # rows kept per dataset in quick mode
RESULTS = Path(os.environ["WSN_RESULTS_DIR"]) if os.environ.get("WSN_RESULTS_DIR") else ROOT / "results"
FIGURES = RESULTS / "figures" if os.environ.get("WSN_RESULTS_DIR") else ROOT / "figures"

# ---- WSN-DS (Almomani et al., 2016) -------------------------------------------------------
WSNDS = DATA / "WSN-DS.csv"                     # 374,661 rows, one per node per LEACH round
LABEL_COLUMN = "Attack_type"                    # the answer column: 0 = Normal, 1-4 = an attack
NORMAL = 0                                      # label value of normal traffic
LABELS = {0: "Normal", 1: "Blackhole", 2: "Flooding", 3: "Grayhole", 4: "TDMA"}
ATTACK_CODES = [1, 2, 3, 4]                     # the four attack label values

# SELF-REPORTED: numbers only the node itself reports ("I sent ..."). A captured node can fake them.
SELF_REPORTED = ["ADV_S", "JOIN_S", "SCH_S", "DATA_S", "Data_Sent_To_BS", "Expaned_Energy"]
# OBSERVED: numbers a neighbour, the cluster head or the sink can also measure ("I received ...").
OBSERVED = ["Is_CH", "Dist_To_CH", "ADV_R", "JOIN_R", "SCH_R", "Rank",
            "DATA_R", "dist_CH_To_BS", "send_code"]
# IDENTIFIERS: who / when (node ID, its cluster head's ID, time). Never model inputs.
IDENTIFIERS = ["id", "who_CH", "Time", "split"]
ALL_FEATURES = OBSERVED + SELF_REPORTED         # the 15 input columns published papers use

# ---- WSN-BFSF (Dener et al., 2024) --------------------------------------------------------
WSNBFSF_FULL = DATA / "WSN-BFSF.csv"            # official Kaggle file, 312,106 rows
WSNBFSF_SUBSET = DATA / "WSN-BFSF_subset.csv"   # public 50,000-row copy, used only if the full file is missing
WSNBFSF_IDENTITY = ["S_Node", "Node_id", "Source_IP_Port", "Src_Node_ID"]  # "who", not "what"

# ---- shared settings ----------------------------------------------------------------------
SEED = 42                      # the default random seed: makes every random step repeatable
SEEDS = [42, 7, 101, 123]      # four seeds: results are reported as a range over these
TEST_SIZE = 0.3                # 30% of rows go to the test set, 70% to training
N_TREES = 100                  # number of decision trees in each Random Forest


def make_rf(seed=SEED, n_trees=N_TREES, balanced=False):
    """The one Random Forest every experiment uses, so all detectors differ only in their input columns.

    balanced=False  standard Random Forest (the setting published WSN-DS papers use)
    balanced=True   class-balanced Random Forest: rare attack classes get more weight in training.
                    It tests whether the class-imbalance fix the literature uses (SMOTE, SMOTE-Tomek)
                    also protects against a lying node. It does not.
    """
    return RandomForestClassifier(n_estimators=n_trees, random_state=seed, n_jobs=-1,
                                  class_weight="balanced" if balanced else None)


def make_mlp(seed=SEED):
    """The one neural network (MLP) recipe, used by e8 and e14: inputs rescaled (mean 0, spread 1),
    two hidden layers of 64 and 32 units, at most 120 passes over the data, stops early when it stops improving."""
    return make_pipeline(StandardScaler(),
                         MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                       max_iter=120, n_iter_no_change=5, random_state=seed))


def quick_sample(table, label_column):
    """Quick-check mode only: a small sample that keeps every class (at least 200 rows each where possible)."""
    if not QUICK or len(table) <= QUICK_ROWS:
        return table
    share = QUICK_ROWS / len(table)
    parts = [g.sample(min(len(g), max(200, int(len(g) * share))), random_state=SEED)
             for _, g in table.groupby(label_column)]
    return pd.concat(parts).sort_index().reset_index(drop=True)


def load_wsnds():
    """WSN-DS as a DataFrame (read only), with the non-feature 'split' column removed."""
    table = pd.read_csv(WSNDS)
    table = table.drop(columns=[c for c in ["split"] if c in table.columns])
    return quick_sample(table, LABEL_COLUMN)


def load_wsnbfsf():
    """WSN-BFSF as (table, label column name). Cleans names and labels in memory only."""
    path = WSNBFSF_FULL if WSNBFSF_FULL.exists() else WSNBFSF_SUBSET
    table = pd.read_csv(path, encoding="utf-8-sig")
    table.columns = [c.strip() for c in table.columns]
    label_column = "Type" if "Type" in table.columns else ("Class" if "Class" in table.columns else table.columns[-1])
    table[label_column] = table[label_column].astype(str).str.strip().str.lower()
    return quick_sample(table, label_column), label_column, path


def attack_recall(predicted, is_attack):
    """Catch rate: of the rows that really are attacks, the share predicted as any attack (label != 0)."""
    return round(float((predicted[is_attack] != NORMAL).mean()), 4)


def save(name, obj):
    """Write a result to results/<name> and say where it went."""
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = RESULTS / name
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)
    print("wrote", path)
    return path
