"""
e12_adaptive_liar.py - a smarter liar against an alarm tuned to 1% false alarms (WSN-DS).

Why this test exists: e10 found that if the old detector's alarm is set on its probability
(alarm when 1 - P(normal) is above the level that gives 1% false alarms) instead of on its top
guess, it catches 0.93 of attacks even when the node copies a random honest cluster head.

A smarter attacker can do better than a random copy. Here each attack row tries K honest
cluster-head records from training and reports the one the detector finds MOST normal
(highest P(normal)). This assumes the attacker can query the detector (a strong attacker).
K = 1 is the random copy of e1/e10; larger K = smarter attacker.

Our detector reads none of the copied columns, so no choice of donor can change its answer.
Output: results/e12_adaptive_liar.json       Runtime: about 5 minutes on 2 CPU cores.
"""
import numpy as np
from sklearn.model_selection import train_test_split

from common import (ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEEDS, SELF_REPORTED, TEST_SIZE,
                    load_wsnds, make_rf, save)

DETECTORS = {"old": (ALL_FEATURES, False), "old_balanced": (ALL_FEATURES, True), "ours": (OBSERVED, False)}
TRIES = [1, 5, 20, 50]            # how many honest cluster-head records the attacker tries per attack row
FALSE_ALARM_BUDGET = 0.01

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
results = {d: {"top_guess": {str(k): [] for k in TRIES}, "alarm_at_1pct": {str(k): [] for k in TRIES}}
           for d in DETECTORS}

for seed in SEEDS:
    train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=seed,
                                             stratify=labels)
    truth = labels[test_rows]
    is_attack = truth != NORMAL
    attack_positions = np.where(is_attack)[0]
    train_normal = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
    honest_ch_values = train_normal[train_normal["Is_CH"] == 1][SELF_REPORTED].values
    normal_positions = np.random.default_rng(seed).permutation(np.where(~is_attack)[0])
    calibrate = normal_positions[: len(normal_positions) // 2]          # sets the 1% alarm level
    for detector, (columns, balanced) in DETECTORS.items():
        model = make_rf(seed, balanced=balanced).fit(wsnds[columns].values[train_rows], labels[train_rows])
        normal_column = list(model.classes_).index(NORMAL)
        test_inputs = wsnds[columns].values[test_rows]
        threshold = float(np.quantile(1 - model.predict_proba(test_inputs[calibrate])[:, normal_column],
                                      1 - FALSE_ALARM_BUDGET))
        self_positions = [columns.index(c) for c in SELF_REPORTED if c in columns]
        donor_columns = [j for j, c in enumerate(SELF_REPORTED) if c in columns]
        random_gen = np.random.default_rng(seed)
        best_p_normal = np.full(len(attack_positions), -1.0)            # most-normal score found so far, per attack row
        best_label = np.zeros(len(attack_positions), dtype=int)
        tried = 0
        for k in TRIES:
            while tried < k:                                            # one more donor for every attack row
                candidate = test_inputs[attack_positions].copy()
                if self_positions:
                    picks = honest_ch_values[random_gen.integers(0, len(honest_ch_values), len(attack_positions))]
                    candidate[:, self_positions] = picks[:, donor_columns]
                probabilities = model.predict_proba(candidate)
                p_normal = probabilities[:, normal_column]
                better = p_normal > best_p_normal
                best_p_normal[better] = p_normal[better]
                best_label[better] = model.classes_[probabilities[better].argmax(axis=1)]
                tried += 1
            results[detector]["top_guess"][str(k)].append(round(float((best_label != NORMAL).mean()), 4))
            results[detector]["alarm_at_1pct"][str(k)].append(round(float(((1 - best_p_normal) > threshold).mean()), 4))
    print("seed", seed, {d: (r["top_guess"][str(TRIES[-1])][-1], r["alarm_at_1pct"][str(TRIES[-1])][-1])
                         for d, r in results.items()}, flush=True)

output = {"tries": TRIES, "seeds": SEEDS, "metric": "attack recall (catch rate) of the smart liar's rows",
          "results": {d: {mode: {k: [min(v), max(v)] for k, v in per_k.items()} for mode, per_k in r.items()}
                      for d, r in results.items()}}
save("e12_adaptive_liar.json", output)
