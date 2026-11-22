"""
s2_consistency.py - the experiment no published paper can run, because no public dataset records
who observed what. SUPPLEMENTARY: uses the data our own simulator (s1) wrote.

Two questions:
  1. Does cross-checking two parties help?
  2. Does the MAC - which stops a malicious cluster head REWRITING the member
     reports that pass through it - actually change detection?
Output: results/s2_consistency.json
"""
import json

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, recall_score
from sklearn.model_selection import train_test_split

from common import DATA, save
from s1_leach_simulator import CONSIST_FEATS, OBS_FEATS, SELF_FEATS

SEED = 42                     # fixed random seed
N_TREES = 300                 # more trees: the simulated data set is small
COLUMN_SETS = {               # name -> input columns
    "self-reported only (what the literature uses)": SELF_FEATS,
    "self + observer-side": SELF_FEATS + OBS_FEATS,
    "self + observer + consistency": SELF_FEATS + OBS_FEATS + CONSIST_FEATS,
    "consistency only": CONSIST_FEATS,
}


def forest():
    return RandomForestClassifier(n_estimators=N_TREES, random_state=SEED, n_jobs=-1)


def run(table, columns):
    """Attack vs normal on these columns: catch rate, balanced class score, false alarm rate."""
    is_attack = (table["label"] != "normal").astype(int)
    if is_attack.nunique() < 2:
        return None
    train_inputs, test_inputs, train_labels, test_labels = train_test_split(
        table[columns], is_attack, test_size=0.3, random_state=SEED, stratify=is_attack)
    model = forest()
    model.fit(train_inputs, train_labels)
    predicted = model.predict(test_inputs)
    true_neg = int(((predicted == 0) & (test_labels == 0)).sum())
    false_pos = int(((predicted == 1) & (test_labels == 0)).sum())
    return {"attack_recall": round(float(recall_score(test_labels, predicted, zero_division=0)), 4),
            "macro_f1": round(float(f1_score(test_labels, predicted, average="macro")), 4),
            "fpr": round(false_pos / max(false_pos + true_neg, 1), 4)}


def per_class(table, columns):
    """Recall per attack type with all columns."""
    class_labels = table["label"]
    train_inputs, test_inputs, train_labels, test_labels = train_test_split(
        table[columns], class_labels, test_size=0.3, random_state=SEED, stratify=class_labels)
    model = forest()
    model.fit(train_inputs, train_labels)
    predicted = model.predict(test_inputs)
    classes = sorted(set(test_labels))
    recalls = recall_score(test_labels, predicted, average=None, labels=classes, zero_division=0)
    return {c: round(float(v), 4) for c, v in zip(classes, recalls)}


report = {"note": ("Evaluated on CLUSTER-HEAD rows only. A blackhole or grayhole "
                   "node only misbehaves while it is acting as cluster head; in "
                   "the rounds where it is an ordinary member it behaves normally "
                   "and is correctly indistinguishable.")}

for scenario, file_name in [("A  NO CRYPTO - malicious CH rewrites member reports", "leach_prov_A_no_crypto.csv"),
                            ("B  WITH MAC  - CH can only suppress, never rewrite", "leach_prov_B_with_mac.csv")]:
    table = pd.read_csv(DATA / file_name)
    ch_rows = table[table.is_ch == 1].copy()          # cluster-head rows only
    block = {"cluster_head_rows": int(len(ch_rows)),
             "attack_rows": int((ch_rows.label != "normal").sum()),
             "feature_sets": {}}
    for tag, columns in COLUMN_SETS.items():
        result = run(ch_rows, columns)
        if result:
            block["feature_sets"][tag] = result
    block["per_class_recall_full"] = per_class(ch_rows, SELF_FEATS + OBS_FEATS + CONSIST_FEATS)
    report[scenario] = block

# the headline comparison: grayhole specifically
grayhole = {}
for scenario, file_name in [("A_no_crypto", "leach_prov_A_no_crypto.csv"), ("B_with_mac", "leach_prov_B_with_mac.csv")]:
    table = pd.read_csv(DATA / file_name)
    ch_rows = table[table.is_ch == 1]
    normal_or_gray = ch_rows[ch_rows.label.isin(["normal", "grayhole"])].copy()
    is_gray = (normal_or_gray.label == "grayhole").astype(int)
    columns = SELF_FEATS + OBS_FEATS + CONSIST_FEATS
    train_inputs, test_inputs, train_labels, test_labels = train_test_split(
        normal_or_gray[columns], is_gray, test_size=0.3, random_state=SEED, stratify=is_gray)
    model = forest()
    model.fit(train_inputs, train_labels)
    predicted = model.predict(test_inputs)
    true_neg = int(((predicted == 0) & (test_labels == 0)).sum())
    false_pos = int(((predicted == 1) & (test_labels == 0)).sum())
    grayhole[scenario] = {"grayhole_recall": round(float(recall_score(test_labels, predicted, zero_division=0)), 4),
                          "fpr": round(false_pos / max(false_pos + true_neg, 1), 4),
                          "top_features": sorted(zip(columns, model.feature_importances_), key=lambda x: -x[1])[:4]}
report["GRAYHOLE_ONLY_does_the_MAC_matter"] = {
    k: {"grayhole_recall": v["grayhole_recall"], "fpr": v["fpr"],
        "top_features": [(f, round(float(i), 4)) for f, i in v["top_features"]]}
    for k, v in grayhole.items()}

print(json.dumps(report, indent=2))
save("s2_consistency.json", report)
