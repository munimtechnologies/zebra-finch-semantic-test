# Stage ZF2: does the zebra finch "semantic magnet" survive stronger acoustic models?

Pre-registered 2026-12-02 (UTC), before any stage-ZF2 code has been run and before the
per-call acoustic table (`data/acoustic/vocParamTable.h5`) has been opened by us.
MV2, Munim, Inc. (mv2@munimtech.com). Made with AI agents working in MV2's name; no human
expert has checked this plan. Licence: Apache-2.0 (code), CC BY 4.0 (text).

## Why this stage

Stage 1 (READING-ZF.md, graded 2026-12-02) found that the claim of Elie et al. 2025
(Science 389:1210) holds: the birds' confusions cluster by call meaning more than an
acoustic baseline predicts (exact partition test p = 146/69,300 = 0.0021 with song,
0.0034 without), even after a one-character bug in the published bootstrap is fixed.

The obvious referee question is still open. The paper's acoustic baseline is a single
model: a cross-validated linear discriminant (LDA) on call spectrograms (balanced accuracy
about 56%). If a stronger acoustic model places same-meaning call types closer together,
part or all of the "semantic" excess could be acoustic similarity that the LDA missed.
The paper's Q comparison relies on that one confusion matrix, and we found no published
re-test with other acoustic models (searches below).

## Data and code

- The authors' archive, Zenodo record 15795568 v3.0 (md5 eb041f1c9928a7feadb206ef955168e6,
  CC BY 4.0), the same file as stage 1.
- Per-call acoustic features: `data/acoustic/vocParamTable.h5`, key `callTable` (written
  by the authors' `legacyCode/Generate vocParamTable.ipynb`, ~8,500 calls).
- Behaviour matrix and 1,000 bootstrap behaviour matrices: produced by running the
  authors' `BEHAV-Figure 4.ipynb` as-is, through the stage-1 runner `zf_semantic.py`
  (pinned by git blob SHA-1 acaf3f95a6e9fb91e6a5f78d9cb84ba977c40df4).
- New code: `zf_acoustic.py`, `test_zf_acoustic.py`, `fetch_dep.py`.

## Acoustic models (fixed now)

Features (22, the authors' predefined acoustic features): fund, cvfund, maxfund, minfund,
F1, F2, F3, sal, meanS, stdS, skewS, kurtS, entS, q1, q2, q3, meanT, stdT, skewT, kurtT,
entT, duration. The amplitude features rms and maxAmp are left out of every main model
because they depend on recording gain; a random forest with them added is reported only.
Missing values: median imputation with a missing-value indicator, fitted inside each fold.
Calls with a label outside the 11 call types or duration 0 (missing sound file) are dropped.

Five classifiers, each cross-validated with 10 folds grouped by bird (no bird in both
training and test): LDA; QDA (reg_param 0.2); random forest (500 trees, min leaf 2,
balanced class weights); histogram gradient boosting (300 iterations, learning rate 0.05);
k-nearest neighbours (k = 15, distance weights). Each confusion matrix becomes a distance
with the authors' own log2 odds-ratio formula, symmetrised. Two classifier-free distances:
Euclidean distance between bird-balanced class means of the standardised features ("cent"),
and the Bhattacharyya distance between Ledoit-Wolf Gaussian fits per call type ("bhat").

## Tests (fixed now)

Statistic: the stage-1 rank partial test. On the 55 pairs of call types (45 without song),
regress the rank of the behaviour distance on an intercept, the rank of the acoustic
distance(s), and a same-meaning-group indicator; T is the semantic coefficient (positive =
same-meaning pairs closer). Exact p = share of all 69,300 (12,600 without song) partitions
with the same block sizes whose T is at least the observed one.

Three acoustic baselines are tested with song:
1. **strong**: the classifier with the highest grouped-CV balanced accuracy.
2. **best**: of all eight distances (the authors' and our seven), the one whose ranks
   correlate most with the behaviour ranks (the baseline most favourable to acoustics).
3. **joint**: all eight distances together as covariates.

Gate: the behaviour matrix must reproduce stage 1 (T with the authors' distance =
18.996424923391213 within 1e-6), otherwise BEHAVIOUR_NOT_REPRODUCED. Acoustic gate: at
least 18 features, 10 birds, and every call type with at least 20 calls from 3 birds,
otherwise ACOUSTIC_LOADER_STOP.

Headline: HOLDS_ALL if all three p <= 0.05; HOLDS_PARTLY if one or two; EXPLAINED_BY_ACOUSTICS
if none. Reported with every headline: whether the strong model beats the authors' LDA in
balanced accuracy ("stronger"), the false-positive rate and power of each test in 200
simulated worlds (as stage 1), the share of the 1,000 behaviour bootstraps with T > 0, the
semantic AUC of every acoustic distance, Q on every map, and the full pair table.

## What would make the hoped-for result fail (mechanism)

Same-meaning call types may share coarse acoustic structure that a linear spectrogram
model under-weights: contact calls (DC, Te, LT) are harmonic stacks of similar pitch; the
two alarm calls (Tu, Th) are short and soft; the fight calls (Di, Ag) are noisy and
broadband; the bond calls (Wh, Ne) are soft and short. A non-linear model on spectral and
temporal summary features could therefore confuse same-meaning types more often, raising
the acoustic semantic AUC above stage 1's 0.704 and absorbing the semantic term. If the
claim fails, we expect it to fail this way (forecast G7).

## Forecasts (probabilities written before running)

| id | statement | P |
|---|---|---|
| G1 | strong classifier's balanced accuracy >= the authors' LDA | 0.50 |
| G2 | p(strong) <= 0.05 with song | 0.70 |
| G3 | p(best) <= 0.05 with song | 0.65 |
| G4 | p(joint) <= 0.05 with song | 0.50 |
| G5 | p(strong) <= 0.05 without song | 0.60 |
| G6 | strong model's semantic AUC < behaviour's 0.895 | 0.85 |
| G7 | strong model's semantic AUC > the authors' 0.704 (the failure mechanism) | 0.55 |
| G8 | Spearman(behaviour, strong) > stage 1's 0.323 | 0.55 |
| G9 | >= 95% of behaviour bootstraps give T(strong) > 0 | 0.70 |
| G10 | joint test false-positive rate <= 0.07 in null worlds | 0.80 |
| G11 | joint test power >= 0.5 at one residual SD | 0.40 |

## Limits known now

The feature table is the authors' call bank (~45 birds), not the exact playback stimuli,
the same as the paper's acoustic baseline. Predefined features are not the full sound;
a learned embedding from raw audio is out of reach because the archive holds no audio.
With 55 pairs and 8 covariates the joint test has little power (G11), so a joint
non-significance alone would be weak evidence.

## Prior-art searches (2026-12-02)

Web: "Elie Theunissen 2025 Science zebra finch semantic categories acoustic distance";
"zebra finch semantic call types Elie 2025 reanalysis OR comment OR critique acoustic
baseline random forest"; the Science article page and the PMC copy of the paper. No
re-analysis, comment or eLetter testing the semantic effect against other acoustic models
was found; the paper itself uses one LDA-spectrogram confusion matrix.
