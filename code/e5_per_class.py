"""
e5_per_class.py - who do we accuse, and are we right? (WSN-DS)

Recall alone says how many guilty rows we flag. It says nothing about how many
innocent ones we also flag, or whether we name the right attack. This measures:

  1. precision   - of everything we accuse, how much is really an attack
  2. per class   - which attack type, and how reliably
  3. per node    - can we name the guilty node, or only say "something is wrong"

Four cases: standard (15 columns) / ours (9 observed) x honest / worst-case lie.
Output: results/e5_per_class.json
"""
import json

import numpy as np
from sklearn.metrics import precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from common import LABEL_COLUMN, LABELS, NORMAL, OBSERVED, SEED, SELF_REPORTED, load_wsnds, make_rf, save

wsnds = load_wsnds()
output = {}

# is a node ID always the same class?
classes_per_id = wsnds.groupby("id")[LABEL_COLUMN].nunique()
output["node_id_is_a_stable_label"] = {
    "ids_total": int(len(classes_per_id)),
    "ids_with_more_than_one_class": int((classes_per_id > 1).sum()),
    "note": ("If an id carries several classes the file mixes simulation runs, "
             "so 'which node' cannot be answered at file level.")}

labels = wsnds[LABEL_COLUMN].values
train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=0.3, random_state=SEED, stratify=labels)


def run(columns, tag, lie=False):
    """Train on the given columns; score honest or worst-case-lie test rows in full detail."""
    inputs = wsnds[columns].copy()
    model = make_rf()
    model.fit(inputs.iloc[train_rows], labels[train_rows])
    scored_inputs = inputs.copy()                                    # a copy: the dataset is never changed
    if lie:
        normal_median = wsnds.loc[wsnds[LABEL_COLUMN] == NORMAL, columns].median()
        attack_index = wsnds.index[wsnds[LABEL_COLUMN] != NORMAL]
        for column in columns:
            if column in SELF_REPORTED:
                scored_inputs.loc[attack_index, column] = normal_median[column]
    predicted = model.predict(scored_inputs.iloc[test_rows])
    truth = labels[test_rows]

    # attack vs normal view
    precision, recall, f1, _ = precision_recall_fscore_support(truth != NORMAL, predicted != NORMAL,
                                                               average="binary", zero_division=0)
    true_neg = int(((predicted == NORMAL) & (truth == NORMAL)).sum())
    false_pos = int(((predicted != NORMAL) & (truth == NORMAL)).sum())
    false_neg = int(((predicted == NORMAL) & (truth != NORMAL)).sum())
    true_pos = int(((predicted != NORMAL) & (truth != NORMAL)).sum())

    # per class
    classes = sorted(set(truth))
    p, r, _, support = precision_recall_fscore_support(truth, predicted, labels=classes, zero_division=0)
    per_class = {LABELS[c]: {"precision": round(float(pi), 4), "recall": round(float(ri), 4), "support": int(si)}
                 for c, pi, ri, si in zip(classes, p, r, support)}

    # of the rows we accuse, how often do we name the RIGHT attack type
    accused = predicted != NORMAL
    right_type = float((predicted[accused] == truth[accused]).mean()) if accused.sum() else 0.0

    return {"detector": tag,
            "accused_rows": int(true_pos + false_pos),
            "of_which_guilty": true_pos, "of_which_innocent": false_pos,
            "precision": round(float(precision), 4),
            "recall": round(float(recall), 4),
            "f1": round(float(f1), 4),
            "false_positive_rate": round(false_pos / max(false_pos + true_neg, 1), 4),
            "missed_attacks": false_neg,
            "correct_attack_type_among_accused": round(right_type, 4),
            "per_class": per_class}


output["A_baseline_all_features_clean"] = run(OBSERVED + SELF_REPORTED, "baseline, clean")
output["B_baseline_all_features_falsified"] = run(OBSERVED + SELF_REPORTED, "baseline, falsified", True)
output["C_ours_observed_only_clean"] = run(OBSERVED, "ours, clean")
output["D_ours_observed_only_falsified"] = run(OBSERVED, "ours, falsified", True)

print(json.dumps({k: (v if not isinstance(v, dict) or "per_class" not in v
                      else {kk: vv for kk, vv in v.items() if kk != "per_class"})
                  for k, v in output.items()}, indent=2))
print("\nPER-CLASS, ours (observed only), falsified:")
for name, v in output["D_ours_observed_only_falsified"]["per_class"].items():
    print("  %-10s precision %.3f  recall %.3f  n=%d" % (name, v["precision"], v["recall"], v["support"]))
save("e5_per_class.json", output)
