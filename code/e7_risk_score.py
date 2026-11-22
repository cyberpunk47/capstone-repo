"""
e7_risk_score.py - turning the model's output into a 0-100 risk score for an operator (WSN-DS).

Use case:      the operator wants one number per record, "how dangerous is this?", with
               bands such as Critical (>=70). The base paper (WIRS) also scores risk.
Old formula:   risk = proba.max(axis=1) * 100
What it does:  a confidently-Normal row gets risk 100. The score is inverted.
               Measured here: AUC 0.402 (below 0.5 = worse than a coin toss),
               99.8% of genuinely Normal rows land in "Critical" (>=70).
               Re-run with the earlier notebook's feature set it came out 0.357;
               either way it is below 0.5, which is the point.

The fix:       risk = (1 - P(Normal)) * 100
Measured here: AUC 0.996, 0.1% of Normal rows Critical, 97.2% of attacks Critical.

One line changes. Everything else in the pipeline is fine.
Run:  python code/e7_risk_score.py          Output: results/e7_risk_score.json
"""
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import ALL_FEATURES, LABEL_COLUMN, NORMAL, SEED, load_wsnds, make_rf, save

CRITICAL = 70                                            # risk at or above this = "Critical" band

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
train_inputs, test_inputs, train_labels, test_labels = train_test_split(
    wsnds[ALL_FEATURES], labels, test_size=0.3, random_state=SEED, stratify=labels)
model = make_rf()
model.fit(train_inputs, train_labels)
class_probabilities = model.predict_proba(test_inputs)   # one column per class, each row sums to 1
normal_column = list(model.classes_).index(NORMAL)

old_risk = class_probabilities.max(axis=1) * 100                  # old formula: confidence in ANY class
fixed_risk = (1 - class_probabilities[:, normal_column]) * 100    # fixed: how unlikely it is to be normal
is_attack = (test_labels != NORMAL).astype(int)


def report(name, risk):
    """AUC (ranking quality) and how many normal / attack rows land in the Critical band."""
    auc = roc_auc_score(is_attack, risk)
    critical = risk >= CRITICAL
    result = {"auc": round(float(auc), 4),
              "normal_rows_marked_critical": round(float(critical[is_attack == 0].mean()), 4),
              "attacks_marked_critical": round(float(critical[is_attack == 1].mean()), 4)}
    print("%-10s" % name, result)
    return result


save("e7_risk_score.json", {"old_max_probability": report("old", old_risk),
                            "fixed_one_minus_P_normal": report("fixed", fixed_risk)})
