"""
e13_reproduce_papers.py - re-run each benchmark paper's pipeline on WSN-DS, three ways (WSN-DS).

For every paper:
  1. THEIR PROTOCOL   the pipeline in the order the paper describes it -> should reproduce their headline score
  2. CORRECT PROTOCOL split first; fit the scaler / balancer / PCA on the training rows only; test on real,
                      untouched rows; identity columns (id, who_CH, Time) left out
  3. UNDER THE LIE    the corrected pipeline, attack rows copy a real honest cluster head (as in e1)

Papers (what each paper states; our assumptions where a paper is silent are marked ASSUMED):
  T24  Talukder et al. 2024 (MLSTL-WSN): StandardScaler -> SMOTE-Tomek on the WHOLE dataset -> 10-fold shuffled CV
       -> Random Forest (Algorithm 1 of the paper). Columns: all inputs in the file (ASSUMED: the paper does not say
       any were dropped). We run 3 of the 10 folds to save time.
  T25  Talukder et al. 2025 (KMS+PCA+RF): StandardScaler -> KMeans-SMOTE on the whole dataset -> PCA, keep components
       with eigenvalue > 1 (Kaiser) -> 5-fold CV -> Random Forest. Same column assumption. 2 of the 5 folds.
  P25  Pandey et al. 2025 (Tabu-RF): all 19 columns "including Id and Time", 80/20 shuffled split, RF with
       n_estimators=100, max_depth=10, then n_estimators and max_depth tuned "by maximizing precision".
       ASSUMED: a grid over the same two settings scored on the test split (the paper names no validation set),
       in place of Tabu search.
  A26  Angurala et al. 2026 (WIRS-RF): WIRS = a*Energy + b*RSSI + c*Distance + d*Advertisement packets + e*Anomaly,
       added as a column for a Random Forest. The weights are not published and WSN-DS has no RSSI column.
       ASSUMED: equal weights on z-scored Expaned_Energy, Dist_To_CH, ADV_S, and an anomaly score
       (mean |z| over the 15 columns); RSSI left out; SMOTE on training rows only.

Output: results/e13_reproduce_papers.json      Runtime: about 40-60 minutes on 2 CPU cores.
"""
import time

import numpy as np
from imblearn.over_sampling import SMOTE, KMeansSMOTE
from imblearn.under_sampling import TomekLinks
from sklearn.decomposition import PCA
from sklearn.metrics import accuracy_score, f1_score, precision_score
from sklearn.model_selection import KFold, train_test_split
from sklearn.preprocessing import StandardScaler

from common import (ALL_FEATURES, LABEL_COLUMN, LABELS, NORMAL, SEED, SELF_REPORTED, load_wsnds, make_rf, save)

wsnds = load_wsnds()
labels = wsnds[LABEL_COLUMN].values
FILE_COLUMNS = [c for c in wsnds.columns if c != LABEL_COLUMN]        # all 18 inputs in the file, incl. id, Time, who_CH
REAL_COUNTS = {LABELS[c]: int((labels == c).sum()) for c in LABELS}
output = {"real_rows_per_class": REAL_COUNTS}
started = time.time()


def log(*parts):
    print("[%5.0f s]" % (time.time() - started), *parts, flush=True)


def scores(truth, predicted):
    is_attack = truth != NORMAL
    return {"accuracy": round(float(accuracy_score(truth, predicted)), 4),
            "macro_f1": round(float(f1_score(truth, predicted, average="macro")), 4),
            "attack_recall": round(float((predicted[is_attack] != NORMAL).mean()), 4),
            "false_alarm_rate": round(float((predicted[~is_attack] != NORMAL).mean()), 4)}


# one corrected split shared by every paper: 70/30, stratified, seed 42, identity columns out
train_rows, test_rows = train_test_split(np.arange(len(wsnds)), test_size=0.3, random_state=SEED, stratify=labels)
is_attack_test = labels[test_rows] != NORMAL
train_normal = wsnds.iloc[train_rows][labels[train_rows] == NORMAL]
honest_ch_values = train_normal[train_normal["Is_CH"] == 1][SELF_REPORTED].values
lie_picks = honest_ch_values[np.random.default_rng(SEED).integers(0, len(honest_ch_values), int(is_attack_test.sum()))]


def lied_copy(table_rows):
    """Copy of the 15 standard columns of the test rows, attack rows reporting an honest cluster head's values."""
    lied = wsnds[ALL_FEATURES].iloc[table_rows].copy()
    attack_index = lied.index[is_attack_test]
    for j, column in enumerate(SELF_REPORTED):
        lied.loc[attack_index, column] = lie_picks[:, j]
    return lied.values


def corrected(balancer=None, use_pca=False, extra=None):
    """Fit scaler (+ balancer + PCA) on training rows only; return honest and lied scores on real test rows."""
    scaler = StandardScaler().fit(wsnds[ALL_FEATURES].values[train_rows])
    train_x = scaler.transform(wsnds[ALL_FEATURES].values[train_rows])
    train_y = labels[train_rows]
    if balancer is not None:
        train_x, train_y = balancer.fit_resample(train_x, train_y)
    pca = None
    if use_pca:
        pca = PCA(random_state=SEED).fit(train_x)
        keep = int((pca.explained_variance_ > 1).sum())
        pca = PCA(n_components=keep, random_state=SEED).fit(train_x)
        train_x = pca.transform(train_x)
    model = make_rf().fit(train_x, train_y)

    def run(raw):
        x = scaler.transform(raw)
        return model.predict(pca.transform(x) if pca is not None else x)
    honest = scores(labels[test_rows], run(wsnds[ALL_FEATURES].values[test_rows]))
    lied = scores(labels[test_rows], run(lied_copy(test_rows)))
    return {"honest": honest, "realistic_lie": lied,
            "pca_components": int(pca.n_components_) if pca is not None else None}


# ---- T24: Talukder 2024, SMOTE-Tomek before 10-fold CV ------------------------------------------
log("T24: SMOTE + Tomek on the whole dataset")
scaled_all = StandardScaler().fit_transform(wsnds[FILE_COLUMNS].values)        # scaler fitted on ALL rows (as published)
smote_x, smote_y = SMOTE(random_state=SEED).fit_resample(scaled_all, labels)  # synthetic rows are appended after the real ones
is_synthetic = np.arange(len(smote_y)) >= len(labels)
tomek = TomekLinks(n_jobs=-1)
balanced_x, balanced_y = tomek.fit_resample(smote_x, smote_y)
balanced_synthetic = is_synthetic[tomek.sample_indices_]
log("T24 balanced rows:", len(balanced_y))
fold_scores = []
for fold, (fold_train, fold_test) in enumerate(KFold(n_splits=10, shuffle=True, random_state=SEED).split(balanced_x)):
    if fold == 3:
        break
    model = make_rf(SEED + fold).fit(balanced_x[fold_train], balanced_y[fold_train])
    predicted = model.predict(balanced_x[fold_test])
    truth = balanced_y[fold_test]
    synthetic_test = balanced_synthetic[fold_test]
    fold_scores.append({"accuracy_all_test_rows": round(float(accuracy_score(truth, predicted)), 4),
                        "share_of_test_rows_synthetic": round(float(synthetic_test.mean()), 4),
                        "accuracy_synthetic_test_rows": round(float(accuracy_score(truth[synthetic_test], predicted[synthetic_test])), 4),
                        "accuracy_real_test_rows": round(float(accuracy_score(truth[~synthetic_test], predicted[~synthetic_test])), 4)})
    log("T24 fold", fold, fold_scores[-1])
synthetic_share = {LABELS[c]: round(float(balanced_synthetic[balanced_y == c].mean()), 4) for c in LABELS}
log("T24 corrected protocol")
output["T24_Talukder_2024"] = {
    "published_accuracy_multiclass": 0.9992,
    "their_protocol_3_of_10_folds": fold_scores,
    "share_synthetic_per_class_after_balancing": synthetic_share,
    "corrected_protocol": corrected(balancer=SMOTE(random_state=SEED)),
}
save("e13_reproduce_papers.json", output)
del smote_x, smote_y, balanced_x, balanced_y

# ---- T25: Talukder 2025, KMeans-SMOTE + PCA before 5-fold CV -----------------------------------
log("T25: KMeans-SMOTE on the whole dataset")
try:
    kms_x, kms_y = KMeansSMOTE(random_state=SEED, cluster_balance_threshold=0.01).fit_resample(scaled_all, labels)
    kms_note = "KMeansSMOTE(cluster_balance_threshold=0.01)"
except Exception as error:                                   # KMeans-SMOTE can fail to find usable clusters
    log("KMeansSMOTE failed:", error, "- using plain SMOTE instead")
    kms_x, kms_y = SMOTE(random_state=SEED).fit_resample(scaled_all, labels)
    kms_note = "plain SMOTE (KMeans-SMOTE failed: %s)" % str(error)[:120]
kms_synthetic = np.arange(len(kms_y)) >= len(labels)
pca_all = PCA(random_state=SEED).fit(kms_x)
keep = int((pca_all.explained_variance_ > 1).sum())
reduced = PCA(n_components=keep, random_state=SEED).fit_transform(kms_x)     # PCA fitted on ALL rows (as published)
log("T25 rows:", len(kms_y), "PCA components kept:", keep)
fold_scores = []
for fold, (fold_train, fold_test) in enumerate(KFold(n_splits=5, shuffle=True, random_state=SEED).split(reduced)):
    if fold == 2:
        break
    model = make_rf(SEED + fold).fit(reduced[fold_train], kms_y[fold_train])
    predicted = model.predict(reduced[fold_test])
    truth = kms_y[fold_test]
    synthetic_test = kms_synthetic[fold_test]
    fold_scores.append({"accuracy_all_test_rows": round(float(accuracy_score(truth, predicted)), 4),
                        "share_of_test_rows_synthetic": round(float(synthetic_test.mean()), 4),
                        "accuracy_synthetic_test_rows": round(float(accuracy_score(truth[synthetic_test], predicted[synthetic_test])), 4),
                        "accuracy_real_test_rows": round(float(accuracy_score(truth[~synthetic_test], predicted[~synthetic_test])), 4)})
    log("T25 fold", fold, fold_scores[-1])
log("T25 corrected protocol")
try:
    t25_balancer = KMeansSMOTE(random_state=SEED, cluster_balance_threshold=0.01)
    t25_corrected = corrected(balancer=t25_balancer, use_pca=True)
except Exception:
    t25_corrected = corrected(balancer=SMOTE(random_state=SEED), use_pca=True)
output["T25_Talukder_2025"] = {
    "published_accuracy": 0.9994, "balancer_used": kms_note, "pca_components_kept": keep,
    "their_protocol_2_of_5_folds": fold_scores,
    "share_synthetic_per_class_after_balancing": {LABELS[c]: round(float(kms_synthetic[kms_y == c].mean()), 4) for c in LABELS},
    "corrected_protocol": t25_corrected,
}
save("e13_reproduce_papers.json", output)
del kms_x, kms_y, reduced

# ---- P25: Pandey 2025, Id and Time as inputs, 80/20 split, depth-10 RF then tuning --------------
log("P25")
p_train, p_test = train_test_split(np.arange(len(wsnds)), test_size=0.2, random_state=SEED, shuffle=True)
p_inputs = wsnds[FILE_COLUMNS].values
grid = []
for n_trees in [50, 100, 200]:
    for depth in [10, 20, None]:
        model = make_rf(n_trees=n_trees).set_params(max_depth=depth).fit(p_inputs[p_train], labels[p_train])
        predicted = model.predict(p_inputs[p_test])
        grid.append({"n_estimators": n_trees, "max_depth": depth,
                     "accuracy": round(float(accuracy_score(labels[p_test], predicted)), 4),
                     "weighted_precision": round(float(precision_score(labels[p_test], predicted, average="weighted")), 4)})
        log("P25 grid", grid[-1])
best = max(grid, key=lambda g: g["weighted_precision"])
# identity leakage: the same tuned model with and without id / who_CH / Time, tested on NODE NUMBERS never seen
node_number = (wsnds["id"] % 1000).values
held_out_nodes = set(np.random.default_rng(SEED).permutation(np.unique(node_number))[:20])     # 20 of 100 nodes
unseen = np.isin(node_number, list(held_out_nodes))
identity_test = {}
for name, columns in [("with_id_time_who_CH", FILE_COLUMNS), ("without_identity", ALL_FEATURES)]:
    model = make_rf().set_params(max_depth=best["max_depth"], n_estimators=best["n_estimators"])
    model.fit(wsnds[columns].values[~unseen], labels[~unseen])
    identity_test[name] = scores(labels[unseen], model.predict(wsnds[columns].values[unseen]))
    log("P25 unseen nodes", name, identity_test[name])
output["P25_Pandey_2025"] = {
    "published_accuracy_initial_then_tuned": [0.9942, 0.9967],
    "their_protocol_grid": grid, "best_by_precision": best,
    "unseen_node_numbers_20_of_100": identity_test,
    "corrected_protocol": corrected(),
}
save("e13_reproduce_papers.json", output)

# ---- A26: Angurala 2026, a WIRS column added to a Random Forest (approximation) ------------------
log("A26")
z = (wsnds[ALL_FEATURES] - wsnds[ALL_FEATURES].iloc[train_rows].mean()) / wsnds[ALL_FEATURES].iloc[train_rows].std()


def wirs(table):
    """Equal-weight WIRS from z-scored columns (weights not published; WSN-DS has no RSSI)."""
    zt = (table - wsnds[ALL_FEATURES].iloc[train_rows].mean()) / wsnds[ALL_FEATURES].iloc[train_rows].std()
    anomaly = zt.abs().mean(axis=1)
    return ((zt["Expaned_Energy"] + zt["Dist_To_CH"] + zt["ADV_S"] + anomaly) / 4).values


train_table = wsnds[ALL_FEATURES].iloc[train_rows]
train_x = np.column_stack([train_table.values, wirs(train_table)])
train_x, train_y = SMOTE(random_state=SEED).fit_resample(train_x, labels[train_rows])
model = make_rf().fit(train_x, train_y)
test_table = wsnds[ALL_FEATURES].iloc[test_rows]
honest = scores(labels[test_rows], model.predict(np.column_stack([test_table.values, wirs(test_table)])))
lied_values = lied_copy(test_rows)
lied_table = test_table.copy()
lied_table.loc[:, :] = lied_values
lied = scores(labels[test_rows], model.predict(np.column_stack([lied_values, wirs(lied_table)])))
output["A26_Angurala_2026"] = {"published_accuracy": 0.98, "honest": honest, "realistic_lie": lied,
                               "note": "approximation: equal weights, no RSSI column in WSN-DS, ADV_S as 'advertisement packets sent out'"}
log("A26", honest, lied)
save("e13_reproduce_papers.json", output)
log("done")
