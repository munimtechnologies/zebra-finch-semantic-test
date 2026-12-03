# Reading of stage ZF2 (graded 2026-12-03)

Does the zebra finch "semantic magnet" (Elie et al. 2025, Science 389:1210) survive stronger
acoustic models? Graded against PREREG-ZF2.md (registered 2026-12-02, commit 4d9a275, before
any ZF2 code ran or the per-call acoustic table was opened).

MV2, Munim, Inc. (mv2@munimtech.com). Made with AI agents working in MV2's name; no human
expert has checked this reading. Licence: CC BY 4.0 (text).

## Run

- Sealed job zf-acoustic-v1 (Tango, 2026-12-03 18:19-18:56 UTC, 2 CPU / 2 GB, peak 1.34 GB).
  Unit tests passed (step 1), fetch verified the Zenodo archive md5 (step 2), run (step 3) took
  1,812 s. Raw outputs, unmodified: results/zf2/results_zf2.json, results/zf2/grade_zf2.json,
  results/zf2/acoustic_models.json.
- Behaviour gate: T with the authors' distance = 18.996424923391213, identical to stage 1. PASS.
- Acoustic gate: 21 features, 45 birds, 7,943 calls; every call type has >= 20 calls from >= 3
  birds (smallest: Di, 37 calls from 10 birds). PASS.

## Deviations from the registration (all disclosed, none chosen after seeing results)

1. The registered 22nd feature, `duration`, is not a column of `callTable`; 21 features were
   used (the gate needs 18). The loader recorded this before any model was fitted
   (`features_missing: ["duration"]`).
2. Because there is no duration column, the registered rule "drop calls with duration 0" could
   not be applied; all 7,943 calls with one of the 11 labels were used.

## Headline: HOLDS_ALL

Exact partition tests (rank partial regression, T = same-meaning coefficient), with song,
11 call types, 55 pairs, 69,300 partitions:

| baseline | distance | T | exact p |
|---|---|---|---|
| authors (stage 1) | spectrogram LDA confusions | 18.996 | 0.0021 |
| strong | gradient boosting (best grouped-CV balanced accuracy, 0.5647) | 17.433 | 0.0025 |
| best | Bhattacharyya distance (Spearman with behaviour 0.569, the highest) | 12.203 | 0.0119 |
| joint | all eight distances as covariates | 12.559 | 0.0163 |

All three registered p-values are <= 0.05, so the headline is HOLDS_ALL.

Without song (10 types, 45 pairs, 12,600 partitions): strong p = 0.0057; best (Bhattacharyya)
p = 0.0358; joint p = 0.0932 (not significant; reported, not part of the headline).

## Forecasts, checked by hand

| id | statement | P | outcome | numbers |
|---|---|---|---|---|
| G1 | strong balanced accuracy >= authors' LDA | 0.50 | TRUE | 0.5647 vs 0.5630 (margin 0.0018) |
| G2 | p(strong) <= 0.05 with song | 0.70 | TRUE | 0.0025 |
| G3 | p(best) <= 0.05 with song | 0.65 | TRUE | 0.0119 |
| G4 | p(joint) <= 0.05 with song | 0.50 | TRUE | 0.0163 |
| G5 | p(strong) <= 0.05 without song | 0.60 | TRUE | 0.0057 |
| G6 | strong semantic AUC < behaviour 0.895 | 0.85 | TRUE | 0.745 |
| G7 | strong semantic AUC > authors' 0.704 | 0.55 | TRUE | 0.745 |
| G8 | Spearman(behaviour, strong) > 0.323 | 0.55 | TRUE | 0.407 |
| G9 | >= 95% bootstraps give T(strong) > 0 | 0.70 | TRUE | 1,000 of 1,000 |
| G10 | joint false-positive rate <= 0.07 (null worlds, with song) | 0.80 | TRUE | 0.04 |
| G11 | joint power >= 0.5 at one residual SD | 0.40 | TRUE | 0.675 |

Brier = (0.25 + 0.09 + 0.1225 + 0.25 + 0.16 + 0.0225 + 0.2025 + 0.2025 + 0.09 + 0.04 + 0.36) / 11
= 1.79 / 11 = 0.1627, equal to the job's 0.16272727.

## What the numbers say beyond the headline

1. **The classifiers are not much stronger.** On the 21 predefined features, five bird-grouped
   classifiers reach balanced accuracy 0.490 (kNN) to 0.565 (gradient boosting); the authors'
   spectrogram LDA has 0.563. "Strong" beats it by 0.0018, so G1 held only just. A random forest
   with the two gain-dependent amplitude features added reaches 0.599 (reported only).
2. **Distribution-level distances see much more of the meaning structure in sound.** The
   probability that a same-meaning pair is acoustically closer than a cross-meaning pair (semantic
   AUC) is 0.704 for the authors' distance, 0.70-0.77 for the five classifiers, but 0.857 for the
   class-centroid distance and 0.864 for the Bhattacharyya distance, close to behaviour's 0.895.
   The paper's single baseline understates how much meaning-like grouping the sounds themselves
   carry.
3. **That extra acoustic structure absorbs part of the semantic effect, not all of it.** With
   song, T drops from 18.996 to 12.203 under the Bhattacharyya baseline (-35.8%) and to 12.559
   with all eight distances (-33.9%); every p stays below 0.02. Without song, T drops from 13.021
   to 6.752 (-48.1%, p = 0.036) and to 5.230 jointly (-59.8%, p = 0.093).
4. **Calibration.** In 200 simulated null worlds the strong and joint tests fired 4% of the time
   with song (6% and 8% without); the "best" test fired 9% with song (it picks the distance most
   like behaviour, so it is slightly liberal), which is still far above its observed p = 0.012.
   Power at a one-residual-SD semantic effect is 0.65-0.71 for all three.
5. **Bootstraps.** All 1,000 behaviour bootstraps give T > 0 for strong, best and joint with
   song (median T 16.88, 12.03, 12.34); without song 1,000, 994 and 999 of 1,000.

## Reading

The claim survives the obvious referee objection on the authors' own data: replacing the single
spectrogram-LDA baseline with five other classifiers, two classifier-free distribution distances,
or all eight at once leaves a significant same-meaning excess in the birds' confusions with song
(p 0.0025 to 0.016). It is smaller than the published comparison suggests: between a third and a
half of the excess is matched by acoustic similarity once acoustic distance is measured between
whole call-type distributions rather than through one classifier's confusions, and without song
the joint test no longer reaches 0.05. A fair one-line summary: zebra finches group calls by
meaning beyond what these acoustic models capture, but sound explains more of the grouping than
the paper's baseline shows.

My forecasts were again underconfident (all 11 held; mean probability 0.62); shade future
"the claim holds" forecasts up for this dataset.

## Limits

55 pairs (45 without song) from 11 call types, meaning groups as defined by the authors; predefined
features are summaries, not the full sound; the archive holds no audio, so a learned audio
embedding (the strongest acoustic model one could build) was not tested; the feature table is the
authors' call bank, not the exact playback stimuli. Discrimination, reaction time and the
generalisation experiment were not re-tested.
