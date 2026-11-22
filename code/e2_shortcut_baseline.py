"""
e2_shortcut_baseline.py - can a rule with no learning match the AI? (WSN-DS)

In WSN-DS every Blackhole, Grayhole and Flooding row (and 93.6% of TDMA rows) is
a cluster-head row. So the rule "flag every cluster head" is a strong baseline.
This script measures:
  1. that rule (no learning)
  2. our observed-column model, with and without the Is_CH column
  3. both models on cluster-head rows only (is the model doing more than "is it a CH"?)

Output: results/e2_shortcut_baseline.json
"""
import numpy as np
from sklearn.model_selection import train_test_split

from common import ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEED, TEST_SIZE, load_wsnds, make_rf, save

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values


def stats(flagged, is_attack):
    """Catch rate, alarm precision and false alarm rate from two True/False arrays."""
    true_pos = int((flagged & is_attack).sum())       # attacks we flagged
    false_pos = int((flagged & ~is_attack).sum())     # normal rows we flagged (false alarms)
    false_neg = int((~flagged & is_attack).sum())     # attacks we missed
    true_neg = int((~flagged & ~is_attack).sum())     # normal rows we let pass
    return {"recall": round(true_pos / (true_pos + false_neg), 4),
            "precision": round(true_pos / max(true_pos + false_pos, 1), 4),
            "false_alarm_rate": round(false_pos / (false_pos + true_neg), 4)}


def rf_eval(train_rows, test_rows, columns):
    """Train a standard Random Forest on these rows and columns, score it on the test rows."""
    model = make_rf()
    model.fit(wsnds[columns].values[train_rows], labels[train_rows])
    is_attack = labels[test_rows] != NORMAL
    return stats(model.predict(wsnds[columns].values[test_rows]) != NORMAL, is_attack)


output = {}
ch_share_per_class = wsnds.groupby(LABEL_COLUMN)["Is_CH"].mean().round(4)
output["share_of_rows_that_are_cluster_heads"] = {int(k): float(v) for k, v in ch_share_per_class.items()}

train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=SEED, stratify=labels)
is_attack_test = labels[test_rows] != NORMAL
output["rule_flag_every_cluster_head"] = stats(wsnds["Is_CH"].values[test_rows] == 1, is_attack_test)
output["observed_model"] = rf_eval(train_rows, test_rows, OBSERVED)
observed_without_is_ch = [c for c in OBSERVED if c != "Is_CH"]
output["observed_model_without_Is_CH"] = rf_eval(train_rows, test_rows, observed_without_is_ch)

# cluster-head rows only: here "is it a cluster head" can no longer help
ch_rows = np.where(wsnds["Is_CH"].values == 1)[0]
ch_train_rows, ch_test_rows = train_test_split(ch_rows, test_size=TEST_SIZE, random_state=SEED, stratify=labels[ch_rows])
output["CH_rows_only"] = {
    "n_test": int(len(ch_test_rows)), "attack_share": round(float((labels[ch_test_rows] != NORMAL).mean()), 3),
    "standard_model": rf_eval(ch_train_rows, ch_test_rows, ALL_FEATURES),
    "observed_model": rf_eval(ch_train_rows, ch_test_rows, OBSERVED),
}
for key, value in output.items():
    print(key, value)
save("e2_shortcut_baseline.json", output)
