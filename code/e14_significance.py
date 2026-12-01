"""
e14_significance.py - is the difference between the old detector and ours real, or luck? (WSN-DS)

Two standard checks, on the same test rows (seed 42, 70/30 split):

  1. BOOTSTRAP 95% CONFIDENCE INTERVAL (CI95)
     Re-draw the attack test rows 1,000 times with replacement and recompute the catch rate each time.
     The middle 95% of those 1,000 values is the CI95: the range the true catch rate very likely lies in.
     If two CI95 ranges do not overlap, the gap is not luck.

  2. McNEMAR TEST (exact, two-sided)
     Looks only at attack rows where the two detectors DISAGREE:
       b = rows the old detector caught and ours missed
       c = rows ours caught and the old detector missed
     If both detectors were equally good, b and c would be about equal. The p-value is the chance of a
     split at least this uneven if they were equal. p < 0.05 = the difference is statistically significant.

Conditions: HON (nobody lies) and LIE-R (attack rows copy a real honest cluster head's self-reported values).
Models:     STD-RF (15 columns, as published papers) and OBS-RF (ours, 9 observed columns),
            plus the two neural networks STD-MLP (15) and OBS-MLP (9), each compared with OBS-RF (ours).

Output: results/e14_significance.json       Runtime: about 1-3 minutes on 2 CPU cores.
"""
import numpy as np
from scipy.stats import binomtest
from sklearn.model_selection import train_test_split

import warnings

from sklearn.exceptions import ConvergenceWarning

from common import (ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEED, SELF_REPORTED, TEST_SIZE,
                    load_wsnds, make_mlp, make_rf, save)

warnings.filterwarnings("ignore", category=ConvergenceWarning)

N_BOOT = 1000                                   # bootstrap resamples
MODELS = {"STD-RF": (make_rf, ALL_FEATURES), "OBS-RF": (make_rf, OBSERVED),          # name -> (recipe, columns)
          "STD-MLP": (make_mlp, ALL_FEATURES), "OBS-MLP": (make_mlp, OBSERVED)}
RF_PAIR = ["STD-RF", "OBS-RF"]                  # the main comparison (old vs ours)
MLP_MODELS = ["STD-MLP", "OBS-MLP"]             # each compared with OBS-RF (ours)

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=SEED, stratify=labels)
is_attack = labels[test_rows] != NORMAL
train_normal = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
honest_ch_values = train_normal[train_normal["Is_CH"] == 1][SELF_REPORTED].values
lie_values = honest_ch_values[np.random.default_rng(SEED).integers(0, len(honest_ch_values), int(is_attack.sum()))]

caught = {}            # (model, condition) -> True/False for every attack test row
false_alarm = {}       # model -> True/False for every normal test row (flagged = false alarm)
for model_name, (recipe, columns) in MODELS.items():
    model = recipe(SEED).fit(wsnds[columns].values[train_rows], labels[train_rows])
    test_inputs = wsnds[columns].iloc[test_rows].copy()
    predicted = model.predict(test_inputs.values)
    caught[(model_name, "HON")] = predicted[is_attack] != NORMAL
    false_alarm[model_name] = predicted[~is_attack] != NORMAL
    for j, column in enumerate(SELF_REPORTED):
        if column in columns:
            test_inputs.loc[test_inputs.index[is_attack], column] = lie_values[:, j]
    caught[(model_name, "LIE-R")] = model.predict(test_inputs.values)[is_attack] != NORMAL
    print(model_name, "HON", caught[(model_name, "HON")].mean(), "LIE-R", caught[(model_name, "LIE-R")].mean(), flush=True)

random_gen = np.random.default_rng(SEED)
boot_attack = [random_gen.integers(0, int(is_attack.sum()), int(is_attack.sum())) for _ in range(N_BOOT)]
boot_normal = [random_gen.integers(0, int((~is_attack).sum()), int((~is_attack).sum())) for _ in range(N_BOOT)]


def ci95(values, draws):
    """Point value and bootstrap 95% range of the mean of a True/False array."""
    means = np.array([values[d].mean() for d in draws])
    return {"value": round(float(values.mean()), 4),
            "ci95": [round(float(np.percentile(means, 2.5)), 4), round(float(np.percentile(means, 97.5)), 4)]}


output = {"seed": SEED, "n_attack_test_rows": int(is_attack.sum()), "n_normal_test_rows": int((~is_attack).sum()),
          "bootstrap_resamples": N_BOOT, "recall": {}, "false_alarm_rate": {}, "difference_OBS_minus_STD": {},
          "mcnemar": {}, "ours_vs_mlp": {}}
for model_name in MODELS:
    output["recall"][model_name] = {cond: ci95(caught[(model_name, cond)], boot_attack) for cond in ["HON", "LIE-R"]}
    output["false_alarm_rate"][model_name] = ci95(false_alarm[model_name], boot_normal)


def mcnemar(first, second):
    """Exact McNemar test on two True/False arrays over the same rows: only disagreements count."""
    first_only, second_only = int((first & ~second).sum()), int((~first & second).sum())
    test = binomtest(min(first_only, second_only), first_only + second_only, 0.5) if first_only + second_only else None
    return first_only, second_only, (float("%.3g" % test.pvalue) if test else 1.0), bool(test and test.pvalue < 0.05)


for cond in ["HON", "LIE-R"]:
    old, ours = caught[("STD-RF", cond)], caught[("OBS-RF", cond)]
    difference = np.array([ours[d].mean() - old[d].mean() for d in boot_attack])
    output["difference_OBS_minus_STD"][cond] = {
        "value": round(float(ours.mean() - old.mean()), 4),
        "ci95": [round(float(np.percentile(difference, 2.5)), 4), round(float(np.percentile(difference, 97.5)), 4)]}
    old_only, ours_only = int((old & ~ours).sum()), int((~old & ours).sum())
    test = binomtest(min(old_only, ours_only), old_only + ours_only, 0.5) if old_only + ours_only else None
    output["mcnemar"][cond] = {"old_caught_ours_missed": old_only, "ours_caught_old_missed": ours_only,
                               "p_value": float("%.3g" % test.pvalue) if test else 1.0,
                               "significant_at_0.05": bool(test and test.pvalue < 0.05)}
    print(cond, output["difference_OBS_minus_STD"][cond], output["mcnemar"][cond], flush=True)

# ---- OBS-RF (ours) against each neural network, same rows, same lie ----------------------------
for other in MLP_MODELS:
    output["ours_vs_mlp"][other] = {}
    for cond in ["HON", "LIE-R"]:
        theirs, ours = caught[(other, cond)], caught[("OBS-RF", cond)]
        difference = np.array([ours[d].mean() - theirs[d].mean() for d in boot_attack])
        other_only, ours_only, p_value, significant = mcnemar(theirs, ours)
        output["ours_vs_mlp"][other][cond] = {
            "difference_OBS_RF_minus_other": {
                "value": round(float(ours.mean() - theirs.mean()), 4),
                "ci95": [round(float(np.percentile(difference, 2.5)), 4), round(float(np.percentile(difference, 97.5)), 4)]},
            "other_caught_ours_missed": other_only, "ours_caught_other_missed": ours_only,
            "p_value": p_value, "significant_at_0.05": significant}
        print("OBS-RF vs", other, cond, output["ours_vs_mlp"][other][cond], flush=True)
save("e14_significance.json", output)
