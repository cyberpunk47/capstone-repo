"""
e1_lying_node.py - the headline experiment (WSN-DS).

Question: what happens to a detector when the attacking node lies about the
values it reports about itself?

Three detectors, same Random Forest (100 trees), same 70/30 stratified split:
  standard   - all 15 columns (what published papers use)
  balanced   - all 15 columns, class-balanced (does the imbalance fix also fix the lie?)
  observed   - only the 9 columns someone else can measure (ours)

Three conditions for the attack rows of the test set:
  honest            - nothing changed
  copy_honest_CH    - each attacker copies the 6 self-reported values of a real,
                      honest cluster head from the TRAINING set (realistic lie)
  copy_average_row  - attackers report the median of all normal rows; that row is
                      almost always a member node, so for a cluster head this lie
                      is impossible (worst case / upper bound only)

Repeated over 4 seeds. Metric: attack recall (catch rate). Output: results/e1_lying_node.json
"""
import numpy as np
from sklearn.model_selection import train_test_split

from common import (ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEEDS, SELF_REPORTED, TEST_SIZE,
                    attack_recall, load_wsnds, make_rf, save)

# detector name -> (input columns it reads, class-balanced or not)
DETECTORS = {
    "standard": (ALL_FEATURES, False),
    "balanced": (ALL_FEATURES, True),
    "observed": (OBSERVED, False),
}
CONDITIONS = ["honest", "copy_honest_CH", "copy_average_row"]

wsnds = load_wsnds()                                   # the whole dataset, read only
labels = wsnds[LABEL_COLUMN].values                    # 0 = Normal, 1-4 = attack type
recall_scores = {d: {c: [] for c in CONDITIONS} for d in DETECTORS}   # one list per detector per condition

for seed in SEEDS:
    # 70/30 split of row numbers, class shares kept equal in both parts
    train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE,
                                             random_state=seed, stratify=labels)
    is_attack_test = labels[test_rows] != NORMAL       # True for every real attack row in the test set
    n_attack_rows = int(is_attack_test.sum())          # how many attack rows the liar must cover
    train_normal_rows = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
    # the self-reported values of every honest cluster head in training: the rows a liar copies
    honest_ch_values = train_normal_rows[train_normal_rows["Is_CH"] == 1][SELF_REPORTED].values
    random_gen = np.random.default_rng(seed)           # fixed by the seed, so the same donors are drawn every run
    lie_values = {                                     # what each attack row will report instead of the truth
        "copy_honest_CH": honest_ch_values[random_gen.integers(0, len(honest_ch_values), n_attack_rows)],
        "copy_average_row": np.tile(train_normal_rows[SELF_REPORTED].median().values, (n_attack_rows, 1)),
    }
    for detector, (columns, balanced) in DETECTORS.items():
        model = make_rf(seed, balanced=balanced)
        model.fit(wsnds[columns].values[train_rows], labels[train_rows])
        test_inputs = wsnds[columns].iloc[test_rows].copy()          # a COPY: the dataset is never changed
        recall_scores[detector]["honest"].append(attack_recall(model.predict(test_inputs.values), is_attack_test))
        for lie, values in lie_values.items():
            lied_inputs = test_inputs.copy()
            for j, column in enumerate(SELF_REPORTED):
                if column in columns:                                 # the observed-only detector has none of them
                    lied_inputs.loc[lied_inputs.index[is_attack_test], column] = values[:, j]
            recall_scores[detector][lie].append(attack_recall(model.predict(lied_inputs.values), is_attack_test))
    print("seed", seed, {d: {c: v[-1] for c, v in r.items()} for d, r in recall_scores.items()})

output = {"seeds": SEEDS, "metric": "attack recall on the test set", "results": recall_scores,
          "range": {d: {c: [min(v), max(v)] for c, v in r.items()} for d, r in recall_scores.items()}}
for detector, ranges in output["range"].items():
    print("%-9s" % detector, ranges)
save("e1_lying_node.json", output)
