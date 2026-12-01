# An Intelligent Approach for Anomaly Detection and Security Enhancement in Sensor Networks

Capstone project, LPU: Yasir, Rishikesh, Fareez, Aditya.

**The idea in one line:** published detectors for wireless sensor networks score 98–99.9%, but they read numbers the
attacking node reports about itself. If that node lies, they miss most attacks (catch rate 0.98 → 0.16–0.21).
Our detector (OBS-RF) reads only what *other* nodes observed, so a lie does not change it (0.92 → 0.92).

**Read first:** `results/FINAL_RESULTS.md`: every table, abbreviations, figures and limitations.
(Best viewed on the GitHub page of this repo, or in VS Code with Ctrl+Shift+V for the preview.)
How everything flows: `figures/fig0_ingress_egress.png` and `figures/fig0_network.png`.

---

## 1. Run it on Windows (step by step)

1. **Install Python 3.9 or newer** from https://www.python.org/downloads/ . On the first installer screen tick
   **"Add python.exe to PATH"**.
2. **Open a terminal in this folder:** open the `capstone` folder in File Explorer, click the address bar,
   type `cmd`, press Enter.
3. **Install the packages** (one time, about 2 minutes):
   ```
   py -m pip install -r requirements.txt
   ```
4. **Quick check that everything works** (about 5–10 minutes; uses a small sample, writes to `results_check\`):
   ```
   py run_all.py --check
   ```
   It ends with a PASS/FAIL list. All PASS = your computer runs the project. These numbers are NOT results.
5. **Full run** (about 50 minutes; rewrites `results\` and `figures\`):
   ```
   py run_all.py
   ```
6. **Open** `results\FINAL_RESULTS.md` (on GitHub, or in VS Code with Ctrl+Shift+V).

Or just double-click **`RUN_ME.bat`**: it does steps 3–4 and shows a menu.

If `py` is not found, use `python` instead. On Linux/macOS use `python3`.

**What you see while it runs:** one line per script with its time, and under it the key result, for example:
```
[ 1/15] e1   Lying node: does the lie fool each detector? (~4 min)... 3m 58s  OK
        STD-RF 0.98 -> 0.16-0.21 when the node lies | OBS-RF (ours) 0.92 -> 0.92
```
Everything else each script prints is saved in `logs\<script>.log`. Add `--verbose` to any command to see it all on screen.

| Command | What it does | Time |
|---|---|---|
| `py run_all.py --check` | every script on a small sample, PASS/FAIL list | 5–10 min |
| `py run_all.py` | main experiments e1–e12 + e14, figures, FINAL_RESULTS | ~50 min |
| `py run_all.py --verify` | **proof the numbers are genuine:** re-computes e1, e2, e7, e9, e14 from the raw data and compares with `results\` | ~10 min |
| `py run_all.py --papers` | re-runs the four published pipelines (e13) | ~2 h |
| `py run_all.py --all` | main run + our own simulator (s1–s4) | ~1 h |
| `py run_all.py e1 e14` | only the experiments you name | – |
| `py code\show_results.py` | rebuild the tables from saved results (seconds) | <1 min |
| add `--verbose` | show every line each script prints (normally saved in `logs\`) | – |

---

## 2. Folder layout (only what is needed)

```
capstone/
  README.md            this file
  RUN_ME.bat           double-click menu for Windows
  requirements.txt     the Python packages
  run_all.py           runs everything (check / main / verify / papers)
  data/                WSN-DS.csv, WSN-BFSF.csv (+ leach_prov_*.csv made by s1)
  code/                common.py + one script per experiment (below)
  results/             one .json per experiment + FINAL_RESULTS.md (the tables)
  figures/             fig0 (how it works), fig1, fig2
  papers/              the 10 papers we use (section 4)
```

**Experiments** (`code/`)

| File | Question it answers | Table |
|---|---|---|
| `common.py` | shared settings: columns, seeds, the one Random Forest recipe | – |
| `e1_lying_node.py` | does a lying node fool STD-RF but not OBS-RF? | T5, Fig 1 |
| `e2_shortcut_baseline.py` | how much does "flag every cluster head" score with no learning? | T3 |
| `e3_sensitivity.py` | what if the attacker could also fake one observed column? | T8 |
| `e4_protocols.py` | time split, model size, speed | T9 |
| `e5_per_class.py` | catch rate per attack type | T6 |
| `e6_wsnbfsf_audit.py` | WSN-BFSF: are high scores just memorised node IDs? | T7, Fig 2 |
| `e7_risk_score.py` | approximation of the base paper's WIRS risk score | T1 |
| `e8_neural_net.py` | same test with a neural network (MLP): second algorithm | T5 |
| `e9_scoreboard.py` | one scoreboard of all detectors | T2 |
| `e10_stress_test.py` | every condition × every detector × 4 seeds | T2, T3, T6 |
| `e11_wsnbfsf_stress.py` | WSN-BFSF under random split and unseen nodes | T7 |
| `e12_adaptive_liar.py` | smart liar (LIE-S) and 1%-false-alarm setting (FA1) | T2 |
| `e13_reproduce_papers.py` | re-run four published pipelines | T1 |
| `e14_significance.py` | is the difference real? CI95 + McNemar test | T4 |
| `s1`–`s4` | our own small LEACH simulator (supplementary) | T10 |
| `make_figures.py`, `show_results.py` | figures and the final tables | – |

---

## 3. Are the results genuine? (answer for the teacher)

1. **Same numbers every time.** Every random step uses a fixed seed (42, 7, 101, 123). `py run_all.py --verify`
   re-computes the key experiments from the raw CSV and prints IDENTICAL for each file.
   (A very different scikit-learn version can change the last digit; the conclusions do not change.)
   **Checked on two computers:** the full run on our Windows PC (Python 3.15) and the original Linux run give
   identical numbers in 12 of 14 result files. The only differences: model size in e4 (about 2 KB out of
   39,000 KB, because Python versions save files slightly differently) and the neural network's WSN-BFSF
   Blackhole side-check in e8 (0.47 vs 0.46, 0.29 vs 0.33; not used in any table, and neural networks are
   known to vary slightly between computers). Every accuracy, catch rate and p-value in the tables is the same;
   only the size and speed column of T9 changes, as expected for timings.
2. **Not luck.** Table T4: 95% confidence ranges do not overlap, McNemar p < 0.001.
3. **Two models, same result.** Table T5: Random Forest and a neural network (MLP) are both fooled when they read
   self-reported columns (RF 0.98 → 0.16–0.21, MLP 0.98 → 0.38–0.58) and both hold when they don't
   (OBS-RF 0.92 → 0.92, OBS-MLP 0.86–0.87 → 0.86–0.87). The weakness is in the columns, not in one algorithm.
4. **We reproduce the published numbers first.** Table T1: run their way we get 99.46–99.92%, matching the papers;
   only then do we add the lie.
5. **We say what fails.** Limitations in FINAL_RESULTS: OBS-RF is ~6 points lower when nobody lies, falls to 0 if
   the attacker could fake its cluster-head role, and no model detects brand-new attack types.

---

## 4. The 10 papers we use (`papers/`)

| # | File | Paper | Why we use it |
|---|---|---|---|
| 01 | `01_Angurala2026_BASE.pdf` | Angurala et al., "Advancing WSN security through enhanced intrusion detection techniques", *Wireless Networks* 2026 | **Base paper**: WIRS risk score + RF on WSN-DS, 98% |
| 02 | `02_Talukder2024_MLSTL-WSN.pdf` | Talukder et al., "MLSTL-WSN: ML-based intrusion detection using SMOTETomek in WSNs", *Int. J. Inf. Security* 2024 | Benchmark T24: 99.92% on WSN-DS |
| 03 | `03_Talukder2025_Hybrid-ML.pdf` | Talukder, Khalid & Sultana, "A hybrid ML model for intrusion detection in WSNs leveraging data balancing and dimensionality reduction", *Scientific Reports* 2025 | Benchmark T25: 99.94% on WSN-DS |
| 04 | `04_Pandey2025_Tabu-RF.pdf` | Pandey et al., "Enhancing intrusion detection in WSNs using a Tabu search based optimized random forest", *Scientific Reports* 2025 | Benchmark P25: 99.67% on WSN-DS |
| 05 | `05_Dener2024_WSN-BFSF.pdf` | Dener et al., "WSN-BFSF: a new dataset for attacks detection in WSNs", *IEEE Internet of Things Journal* 2024 | Our second dataset (D24) |
| 06 | `06_Nguyen2024_GSWO-CatBoost.pdf` | Nguyen & Vo, "Enhancing intrusion detection in WSNs using a GSWO-CatBoost approach", *Sensors* 2024 | 99.99% on WSN-BFSF (N24) |
| 07 | `07_Anwar2026_TBS-DL.pdf` | Anwar, Jabeur & Malik, "TBS-DL: Trust-based security framework using deep learning for IoT-enabled WSNs", *J. Engineering Research* 2026 | Trust-based approach: closest idea to "don't trust the node" |
| 08 | `08_Kim-Shon2022_Behavioral-Anomaly.pdf` | Kim & Shon, "Industrial network-based behavioral anomaly detection in AI-enabled smart manufacturing", *J. Supercomputing* 2022 | Behaviour-based (observed) anomaly detection |
| 09 | `09_Masum2025_Review_IEEE-SensorsJ.pdf` | Masum, Raj & Showmik, "Toward efficient and accurate anomaly detection in WSNs: a review", *IEEE Sensors J.* 2025 | Recent review: related work |
| 10 | `10_Babu2026_Review_IEEE-Access.pdf` | Babu & Bagubali, "Enhancing anomaly detection in WSNs: a review of ML and NN-based approaches", *IEEE Access* 2026 | Recent review: related work |

Must also be cited (no PDF needed here): Almomani et al. 2016 (WSN-DS dataset); Arp et al. 2022 "Dos and don'ts of
machine learning in computer security"; Pierazzi et al. 2020 (problem-space attacks); Apruzzese et al. 2022
(ML in cybersecurity in practice).

---

## 5. Data

- `data/WSN-DS.csv`: 374,661 rows, 5 classes (Normal, Blackhole, Grayhole, Flooding, TDMA). Almomani et al. 2016.
- `data/WSN-BFSF.csv`: 312,106 rows (Normal, Blackhole, Flooding, Selective forwarding). Dener et al. 2024, Kaggle.

All abbreviations (STD-RF, OBS-RF, REC, FAR, LIE-R, …) are explained in tables A1–A3 at the top of FINAL_RESULTS.
