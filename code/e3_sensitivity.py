"""
e3_sensitivity.py - how fragile is each model, and is our column split safe? (WSN-DS)

  1. lie in only ONE of the 6 self-reported columns  -> does the standard model still fail?
  2. the attacker can ALSO fake one "observed" column -> how much does our model lose?
  3. random 25% noise on every column (no attacker)   -> random noise vs a targeted lie
  4. which classes the time split (cut at the 70% time point) actually contains

Lies here use the median of normal rows (worst case). Output: results/e3_sensitivity.json
"""
import numpy as np
from sklearn.model_selection import train_test_split

from common import (ALL_FEATURES, LABEL_COLUMN, NORMAL, OBSERVED, SEED, SELF_REPORTED, TEST_SIZE,
                    load_wsnds, make_rf, save)

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=TEST_SIZE, random_state=SEED, stratify=labels)
attack_test_rows = test_rows[labels[test_rows] != NORMAL]           # only the attack rows of the test set
normal_median = wsnds.loc[wsnds[LABEL_COLUMN] == NORMAL].median(numeric_only=True)   # the "average normal row"


def train(columns):
    """A standard Random Forest trained on the training rows, reading only these columns."""
    return make_rf().fit(wsnds[columns].values[train_rows], labels[train_rows])


def recall(model, columns, faked_columns=(), noise=None, random_gen=None):
    """Catch rate on the attack test rows after faking some columns and/or adding random noise."""
    attack_inputs = wsnds[columns].iloc[attack_test_rows].copy()   # a copy: the dataset is never changed
    for column in faked_columns:
        if column in columns:
            attack_inputs[column] = normal_median[column]           # the attacker reports the normal median
    if noise is not None:
        for column in columns:
            attack_inputs[column] = attack_inputs[column] * (1 + random_gen.uniform(-noise, noise, len(attack_inputs)))
    return round(float((model.predict(attack_inputs.values) != NORMAL).mean()), 4)


standard_model, observed_model = train(ALL_FEATURES), train(OBSERVED)
output = {
    "honest": {"standard": recall(standard_model, ALL_FEATURES), "observed": recall(observed_model, OBSERVED)},
    "lie_all_6_self_reported": {"standard": recall(standard_model, ALL_FEATURES, SELF_REPORTED),
                                "observed": recall(observed_model, OBSERVED, SELF_REPORTED)},
    "standard_lie_in_one_column": {c: recall(standard_model, ALL_FEATURES, [c]) for c in SELF_REPORTED},
    "observed_lie_plus_one_observed_column": {c: recall(observed_model, OBSERVED, SELF_REPORTED + [c]) for c in OBSERVED},
    "random_noise_25pct": {
        "standard": recall(standard_model, ALL_FEATURES, noise=0.25, random_gen=np.random.default_rng(SEED)),
        "observed": recall(observed_model, OBSERVED, noise=0.25, random_gen=np.random.default_rng(SEED))},
}
time_cut = wsnds["Time"].quantile(0.70)                              # 70% of rows happen before this time
output["time_split"] = {
    "cut_time": float(time_cut),
    "train_classes": sorted(int(c) for c in wsnds.loc[wsnds.Time <= time_cut, LABEL_COLUMN].unique()),
    "test_classes": sorted(int(c) for c in wsnds.loc[wsnds.Time > time_cut, LABEL_COLUMN].unique()),
    "flooding_last_time": float(wsnds.loc[wsnds[LABEL_COLUMN] == 2, "Time"].max())}
for key, value in output.items():
    print(key, value)
save("e3_sensitivity.json", output)
