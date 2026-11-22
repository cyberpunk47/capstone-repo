"""
e9_scoreboard.py - one table: the SAME stress tests on the old detector and on ours (WSN-DS).

Both are the same Random Forest. Only the input columns differ:
  OLD   all 15 columns  (what published papers use)
  OURS  the 9 observed columns

Five conditions, all measured as attack recall (share of real attacks caught):
  1 honest, random split      the number papers report
  2 attacker copies an honest cluster head   (realistic lie)
  3 attacker copies the average normal row   (worst case, impossible for a CH)
  4 time split                train on early rounds, test on later ones
  5 unseen attack             one attack type removed from training (average of 4)

A detector "survives" a condition if recall stays at or above 0.5.

    python code/e9_scoreboard.py        Output: results/e9_scoreboard.json
"""
import numpy as np
from sklearn.model_selection import train_test_split

from common import (ALL_FEATURES, ATTACK_CODES, LABEL_COLUMN, LABELS, NORMAL, OBSERVED, SEED, SELF_REPORTED,
                    TEST_SIZE, attack_recall, load_wsnds, make_rf, save)

SURVIVES_AT = 0.5                                       # recall at or above this = the detector survives

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
DETECTORS = {"old_15_columns": ALL_FEATURES, "ours_9_observed": OBSERVED}
scores = {d: {} for d in DETECTORS}

# ---- conditions 1-3: random split, honest and two lies -----------------------------------------
train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=SEED, stratify=labels)
is_attack_test = labels[test_rows] != NORMAL
train_normal_rows = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
honest_ch_values = train_normal_rows[train_normal_rows["Is_CH"] == 1][SELF_REPORTED].values
random_gen = np.random.default_rng(SEED)
n_attack_rows = int(is_attack_test.sum())
lie_values = {"2_lie_copy_honest_CH": honest_ch_values[random_gen.integers(0, len(honest_ch_values), n_attack_rows)],
              "3_lie_copy_average_row": np.tile(train_normal_rows[SELF_REPORTED].median().values, (n_attack_rows, 1))}

for detector, columns in DETECTORS.items():
    model = make_rf().fit(wsnds[columns].values[train_rows], labels[train_rows])
    test_inputs = wsnds[columns].iloc[test_rows]
    scores[detector]["1_honest_random_split"] = attack_recall(model.predict(test_inputs.values), is_attack_test)
    for tag, values in lie_values.items():
        lied_inputs = test_inputs.copy()
        for j, column in enumerate(SELF_REPORTED):
            if column in columns:
                lied_inputs.loc[lied_inputs.index[is_attack_test], column] = values[:, j]
        scores[detector][tag] = attack_recall(model.predict(lied_inputs.values), is_attack_test)

# ---- condition 4: time split ---------------------------------------------------------------
time_cut = wsnds["Time"].quantile(0.70)
past, future = wsnds[wsnds.Time <= time_cut], wsnds[wsnds.Time > time_cut]
is_attack_future = future[LABEL_COLUMN].values != NORMAL
for detector, columns in DETECTORS.items():
    model = make_rf().fit(past[columns].values, past[LABEL_COLUMN].values)
    scores[detector]["4_time_split"] = attack_recall(model.predict(future[columns].values), is_attack_future)

# ---- condition 5: attack type never seen in training ------------------------------------------
for detector, columns in DETECTORS.items():
    per_attack = {}
    for held_out in ATTACK_CODES:
        train_part, unseen_attack = wsnds[wsnds[LABEL_COLUMN] != held_out], wsnds[wsnds[LABEL_COLUMN] == held_out]
        model = make_rf()
        model.fit(train_part[columns].values, (train_part[LABEL_COLUMN] != NORMAL).astype(int))
        per_attack[LABELS[held_out]] = round(float(model.predict(unseen_attack[columns].values).mean()), 4)
    scores[detector]["5_unseen_attack_mean"] = round(float(np.mean(list(per_attack.values()))), 4)
    scores[detector]["5_unseen_attack_per_class"] = per_attack

conditions = ["1_honest_random_split", "2_lie_copy_honest_CH", "3_lie_copy_average_row", "4_time_split",
              "5_unseen_attack_mean"]
output = {"metric": "attack recall (share of real attacks caught)", "survives_if": ">= 0.50", "scores": scores,
          "survived": {d: sum(1 for c in conditions if scores[d][c] >= SURVIVES_AT) for d in DETECTORS}}

width = max(len(c) for c in conditions) + 2
print("\n%-*s %12s %12s" % (width, "condition", "OLD 15 cols", "OURS 9 cols"))
for c in conditions:
    print("%-*s %12.4f %12.4f" % (width, c, scores["old_15_columns"][c], scores["ours_9_observed"][c]))
print("%-*s %12s %12s" % (width, "conditions survived (recall >= 0.5)",
                          "%d / 5" % output["survived"]["old_15_columns"], "%d / 5" % output["survived"]["ours_9_observed"]))
save("e9_scoreboard.json", output)
