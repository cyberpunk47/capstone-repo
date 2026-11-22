"""
e8_neural_net.py - does deep learning escape the shortcuts? Same tests, neural network instead of RF.

Model: MLP (multi-layer perceptron = a basic neural network) with 2 hidden layers (64, 32),
inputs scaled first, early stopping. It comes with scikit-learn, so no new install.

Tests (the same as e1 and e6, so the numbers compare directly):
  WSN-DS    standard (15 columns) vs observed-only (9 columns), honest vs a lying cluster head
  WSN-BFSF  random split vs nodes never seen in training, with and without ID columns

If the neural network also falls on the lie and on unseen nodes, the problem is the INPUT
(what the columns contain), not the algorithm. That is the point the paper makes.

    python code/e8_neural_net.py          Output: results/e8_neural_net.json
To try another network, change make_model() only.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from common import (ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEED, SEEDS, SELF_REPORTED, TEST_SIZE,
                    WSNBFSF_FULL, WSNBFSF_IDENTITY, WSNBFSF_SUBSET, load_wsnbfsf, load_wsnds, save)

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", message="invalid value encountered in sqrt")


def make_model(seed=SEED):
    """The only place to change the network (layers, neurons, epochs)."""
    return make_pipeline(StandardScaler(),                     # rescale each column to mean 0, spread 1
                         MLPClassifier(hidden_layer_sizes=(64, 32), early_stopping=True,
                                       max_iter=120, n_iter_no_change=5, random_state=seed))


output = {"model": "MLP (64, 32), scaled inputs, early stopping, max 120 epochs", "summary": {}}

# ---- WSN-DS: the lying cluster head ----------------------------------------------------------
MLP_SEEDS = SEEDS[:3]                                 # 42, 7, 101: the network is re-trained once per seed
wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
per_seed = {"standard_15_columns": {"honest": [], "copy_honest_CH": []},
            "observed_9_columns": {"honest": [], "copy_honest_CH": []}}
for seed in MLP_SEEDS:
    train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=seed, stratify=labels)
    is_attack_test = labels[test_rows] != NORMAL
    train_normal_rows = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
    honest_ch_values = train_normal_rows[train_normal_rows["Is_CH"] == 1][SELF_REPORTED].values
    lie_values = honest_ch_values[np.random.default_rng(seed).integers(0, len(honest_ch_values), int(is_attack_test.sum()))]
    for name, columns in [("standard_15_columns", ALL_FEATURES), ("observed_9_columns", OBSERVED)]:
        model = make_model(seed).fit(wsnds[columns].values[train_rows], labels[train_rows])
        test_inputs = wsnds[columns].iloc[test_rows].copy()
        honest = float((model.predict(test_inputs.values)[is_attack_test] != NORMAL).mean())
        for j, column in enumerate(SELF_REPORTED):
            if column in columns:
                test_inputs.loc[test_inputs.index[is_attack_test], column] = lie_values[:, j]
        lied = float((model.predict(test_inputs.values)[is_attack_test] != NORMAL).mean())
        per_seed[name]["honest"].append(round(honest, 4))
        per_seed[name]["copy_honest_CH"].append(round(lied, 4))
        print("WSN-DS seed", seed, name, round(honest, 4), "->", round(lied, 4), flush=True)
wsnds_scores = {name: {cond: [min(v), max(v)] for cond, v in conds.items()} for name, conds in per_seed.items()}
output["seeds"] = MLP_SEEDS
output["wsnds"] = wsnds_scores                       # [lowest, highest] over the seeds
output["wsnds_per_seed"] = per_seed


def span(pair):
    low, high = "%.2f" % pair[0], "%.2f" % pair[1]
    return low if low == high else low + "-" + high


output["summary"]["WSN-DS standard, honest -> lying CH"] = "%s -> %s" % (
    span(wsnds_scores["standard_15_columns"]["honest"]), span(wsnds_scores["standard_15_columns"]["copy_honest_CH"]))
output["summary"]["WSN-DS observed-only, honest -> lying CH"] = "%s -> %s" % (
    span(wsnds_scores["observed_9_columns"]["honest"]), span(wsnds_scores["observed_9_columns"]["copy_honest_CH"]))

# ---- WSN-BFSF: random split vs unseen nodes ----------------------------------------------------
path = WSNBFSF_FULL if WSNBFSF_FULL.exists() else WSNBFSF_SUBSET
if path.exists():
    bfsf, _, _ = load_wsnbfsf()                          # sampled in quick mode
    label_column = "Type" if "Type" in bfsf.columns else ("Class" if "Class" in bfsf.columns else bfsf.columns[-1])
    class_names = bfsf[label_column].astype(str).str.strip().str.lower()
    classes = sorted(class_names.unique())
    class_numbers = class_names.map({c: i for i, c in enumerate(classes)}).values   # numbers, not text (needed by MLP)
    BLACKHOLE = classes.index("blackhole")
    input_columns = [c for c in bfsf.columns if c not in (label_column, "behaviour")]
    inputs = bfsf[input_columns].apply(pd.to_numeric, errors="coerce").fillna(-1.0)
    inputs = inputs.loc[:, inputs.std() > 0]            # drop columns that never change (they upset scaling)
    input_columns = list(inputs.columns)

    def blackhole_recall(true_numbers, predicted_numbers):
        return round(float((predicted_numbers[true_numbers == BLACKHOLE] == BLACKHOLE).mean()), 4)

    bfsf_scores = {}
    train_rows, test_rows = train_test_split(np.arange(len(bfsf)), test_size=TEST_SIZE, random_state=SEED,
                                             stratify=class_numbers)
    model = make_model().fit(inputs.values[train_rows], class_numbers[train_rows])
    bfsf_scores["random_split_all_columns"] = blackhole_recall(class_numbers[test_rows], model.predict(inputs.values[test_rows]))
    for tag, columns in [("unseen_nodes_all_columns", input_columns),
                         ("unseen_nodes_no_id", [c for c in input_columns if c not in WSNBFSF_IDENTITY])]:
        predicted = np.empty(len(bfsf), dtype=int)
        for fold, (fold_train, fold_test) in enumerate(GroupKFold(n_splits=5).split(inputs, class_numbers, bfsf["S_Node"].values)):
            predicted[fold_test] = make_model(SEED + fold).fit(inputs[columns].values[fold_train],
                                                               class_numbers[fold_train]).predict(inputs[columns].values[fold_test])
        bfsf_scores[tag] = blackhole_recall(class_numbers, predicted)
    print("WSN-BFSF Blackhole recall", bfsf_scores)
    output["wsnbfsf_blackhole_recall"] = bfsf_scores
    output["summary"]["WSN-BFSF Blackhole recall, random split -> unseen nodes -> unseen, no IDs"] = \
        "%.2f -> %.2f -> %.2f" % (bfsf_scores["random_split_all_columns"], bfsf_scores["unseen_nodes_all_columns"],
                                  bfsf_scores["unseen_nodes_no_id"])
save("e8_neural_net.json", output)
