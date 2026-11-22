"""
e6_wsnbfsf_audit.py - second-dataset check on WSN-BFSF (Dener et al., IEEE IoT-J 2024).

Question: does a row-level Random Forest on WSN-BFSF detect attack *behaviour*,
or does it learn *which node IDs* were made malicious in the simulation?

Four tests, same model (Random Forest, 100 trees); random splits use 3 seeds:
  T1 random split, all 17 columns            (the protocol published papers use)
  T2 random split, identity columns removed  (no node IDs / addresses)
  T3 node-held-out split, 5 folds by node    (test nodes never seen in training),
     with and without identity columns
  T4 ID lookup rule, no learning             ("this node ID was bad in training")
Plus three dataset facts: how many nodes carry each attack label, the time window
of each class, and whether a node's own event mix differs by label.

Usage:
    python code/e6_wsnbfsf_audit.py              (data/WSN-BFSF.csv if present, else the 50,000-row subset)
    python code/e6_wsnbfsf_audit.py OTHER.csv    (any copy with the same columns)
Missing cells are filled with -1. Output: results/e6_wsnbfsf_audit.json
"""
import json
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, recall_score
from sklearn.model_selection import GroupKFold, train_test_split

from common import WSNBFSF_IDENTITY, load_wsnbfsf, make_rf, save

label_column = "Type"                     # the answer column (some copies call it "Class")
not_inputs = ["Type", "behaviour"]        # label columns, never model inputs
SEEDS = [42, 7, 123]                      # three seeds for the random splits

if len(sys.argv) > 1:                                  # another copy of the file, given on the command line
    path = sys.argv[1]
    bfsf = pd.read_csv(path, encoding="utf-8-sig")     # read only
    bfsf.columns = [c.strip() for c in bfsf.columns]
else:
    bfsf, _, path = load_wsnbfsf()                     # data/WSN-BFSF.csv (sampled in quick mode)
    path = "data/" + path.name
print("dataset:", path)
if label_column not in bfsf.columns:
    label_column = "Class" if "Class" in bfsf.columns else bfsf.columns[-1]
    not_inputs = [label_column, "behaviour"]
    print("label column used:", label_column)
identity_columns = [c for c in WSNBFSF_IDENTITY if c in bfsf.columns]     # node IDs and addresses
bfsf[label_column] = bfsf[label_column].astype(str).str.strip().str.lower()
classes = sorted(bfsf[label_column].unique())          # blackhole, flooding, forwarding, normal
all_columns = [c for c in bfsf.columns if c not in not_inputs]             # the 17 inputs papers use
columns_without_ids = [c for c in all_columns if c not in identity_columns]
inputs = bfsf[all_columns].apply(pd.to_numeric, errors="coerce").fillna(-1.0)   # numbers only; blanks -> -1
labels = bfsf[label_column].values
output = {"file": path, "rows": int(len(bfsf)), "classes": {c: int((labels == c).sum()) for c in classes},
          "missing_cells": int(bfsf[all_columns].isna().sum().sum()), "features": all_columns,
          "identity": identity_columns}
print(output["rows"], "rows", output["classes"], "missing cells:", output["missing_cells"])


def score(true_labels, predicted):
    """Accuracy, balanced class score, catch rate, false alarm rate and per-attack recall."""
    is_attack = true_labels != "normal"
    result = {"accuracy": round(accuracy_score(true_labels, predicted), 4),
              "macro_f1": round(f1_score(true_labels, predicted, average="macro", labels=classes, zero_division=0), 4),
              "attack_recall": round(float((predicted[is_attack] != "normal").mean()), 4),
              "false_alarm_rate": round(float((predicted[~is_attack] != "normal").mean()), 4)}
    for c in classes:
        if c != "normal" and (true_labels == c).any():
            result["recall_" + c] = round(float(recall_score(true_labels, predicted, labels=[c],
                                                             average="macro", zero_division=0)), 4)
    return result


# ---- Fact 1: are labels a property of the node ID? -----------------------------------------
facts = {}
for c in classes:
    if c == "normal":
        continue
    nodes_with_class = bfsf.loc[labels == c, "S_Node"]
    facts[c] = {"rows": int(len(nodes_with_class)), "distinct_S_Node": int(nodes_with_class.nunique()),
                "Src_Node_ID_values": sorted(int(v) for v in bfsf.loc[labels == c, "Src_Node_ID"].unique())[:10]}
# share of each node's rows that carry its single most common label
label_purity = bfsf.groupby("S_Node")[label_column].agg(lambda s: s.value_counts(normalize=True).iloc[0])
facts["mean_label_purity_per_node"] = round(float(label_purity.mean()), 4)
time_window = bfsf.groupby(label_column)["Time"].agg(["min", "max"]).round(3)
facts["time_window"] = {k: [float(v["min"]), float(v["max"])] for k, v in time_window.iterrows()}
# Fact 3: does a node's own event mix differ by label? (Event-code-1 rows / Event-code-2 rows per node)
node_label = bfsf.groupby("S_Node")[label_column].agg(
    lambda s: s[s != "flooding"].value_counts().index[0] if (s != "flooding").any() else "flooding")
events_per_node = pd.crosstab(bfsf["S_Node"], bfsf["Event"])
if 1 in events_per_node.columns and 2 in events_per_node.columns:
    event_ratio = events_per_node[1] / (events_per_node[2] + 1)
    facts["event1_over_event2_per_node"] = {
        k: [round(float(event_ratio[node_label == k].min()), 3), round(float(event_ratio[node_label == k].max()), 3),
            int((node_label == k).sum())]
        for k in sorted(node_label.unique())}
output["facts"] = facts
print("facts:", json.dumps(facts))

# ---- T1, T2, T4: random split ----------------------------------------------------------------
per_seed = {"T1_random_all": [], "T2_random_no_identity": [], "T4_id_lookup_random": []}
for seed in SEEDS:
    train_rows, test_rows = train_test_split(np.arange(len(bfsf)), test_size=0.3, random_state=seed, stratify=labels)
    for key, columns in [("T1_random_all", all_columns), ("T2_random_no_identity", columns_without_ids)]:
        model = make_rf(seed).fit(inputs[columns].values[train_rows], labels[train_rows])
        per_seed[key].append(score(labels[test_rows], model.predict(inputs[columns].values[test_rows])))
    # T4: no model. Predict the most common training label of the (S_Node, Src_Node_ID) pair.
    pair_train = bfsf["S_Node"].astype(str).values[train_rows] + "|" + bfsf["Src_Node_ID"].astype(str).values[train_rows]
    pair_test = bfsf["S_Node"].astype(str).values[test_rows] + "|" + bfsf["Src_Node_ID"].astype(str).values[test_rows]
    lookup_table = pd.Series(labels[train_rows]).groupby(pair_train).agg(lambda s: s.value_counts().index[0])
    lookup_predicted = pd.Series(pair_test).map(lookup_table).fillna("normal").values
    per_seed["T4_id_lookup_random"].append(score(labels[test_rows], lookup_predicted))

# ---- T3: node-held-out split (GroupKFold on S_Node) -----------------------------------------
# Every test row is recorded at a node the model never saw in training.
per_seed["T3_node_held_out_all"] = []
per_seed["T3_node_held_out_no_identity"] = []
node_groups = bfsf["S_Node"].values
for columns, key in [(all_columns, "T3_node_held_out_all"), (columns_without_ids, "T3_node_held_out_no_identity")]:
    predicted = np.empty(len(bfsf), dtype=object)
    for fold, (train_rows, test_rows) in enumerate(GroupKFold(n_splits=5).split(inputs, labels, node_groups)):
        model = make_rf(42 + fold).fit(inputs[columns].values[train_rows], labels[train_rows])
        predicted[test_rows] = model.predict(inputs[columns].values[test_rows])
    per_seed[key].append(score(labels, predicted.astype(str)))


def low_high(rows):
    """[lowest, highest] of every metric across seeds."""
    return {k: [min(r[k] for r in rows), max(r[k] for r in rows)] for k in rows[0].keys()}


output["results"] = {k: low_high(v) for k, v in per_seed.items()}
output["raw"] = per_seed
for key, value in output["results"].items():
    print(key, value)
save("e6_wsnbfsf_audit.json", output)
