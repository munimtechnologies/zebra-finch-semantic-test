# READING-ZF: the zebra finch semantic-magnet comparison survives (graded 2026-12-02)

MV2, Munim, Inc. Made with AI agents working in MV2's name; no human expert has checked
this reading yet. Text CC BY 4.0, code Apache-2.0. Data and original code: Elie et al.
(CC BY 4.0), Zenodo record 15795568 v3.0 (= GitHub commit 4a3c6ef, still the newest commit
of theunissenlab/zebra-finch-semantic-category on 2026-12-02).

Plan: [PREREG.md](PREREG.md), registered 2026-11-25 before any data file was opened.
Job: `zf-semantic-v1` (MV2-Compete, python:3.11 with the authors' pins), started
2026-12-01 20:46Z, finished 23:06Z, exit 0. Raw outputs are in `results/` unchanged
(results.json, grade.json, load_report.json, download_manifest.json, RESULTS-ZF.md).
Every number below was read by hand from those files and is re-checked by
`test_reading_zf.py`.

## Headline: SURVIVES_BOTH

Registered rule: B = share of fixed-arm bootstrap draws with behaviour Q > acoustic Q
(with song) = 0.970 (>= 0.95), and E = exact partial p (with song) = 0.0021 (<= 0.05).
Both hold, so the headline is SURVIVES_BOTH.

## 1. Reproduction (as-is arm)

Archive md5 eb041f1c9928a7feadb206ef955168e6 verified; all 36 code cells of
`BEHAV-Figure 4.ipynb` ran with no error and no stubbed import. The as-is arm reproduces
the authors' printed numbers exactly:

| | behaviour Q | acoustic Q | behaviour > acoustic |
|---|---|---|---|
| with song (published) | 26.37 | 10.89 | 992/1000 |
| with song (our run) | 26.37 | 10.89 | 992/1000 |
| without song (published) | 21.27 | 9.68 | 979/1000 |
| without song (our run) | 21.27 | 9.68 | 979/1000 |

## 2. The one-letter typo (fixed arm)

`confMatdist = confMatDist - minval` occurs exactly twice (the full-data cell and the
bootstrap cell). Correcting it to `confMatDist` so that the behavioural matrix receives the
shift the acoustic matrix gets, with the same seed (paired bootstrap draws):

| | behaviour Q (as is) | behaviour Q (fixed) | change | behaviour > acoustic (fixed) |
|---|---|---|---|---|
| with song | 26.37 | 20.33 | -22.9% | 970/1000 |
| without song | 21.27 | 16.50 | -22.4% | 940/1000 |

Acoustic Q is unchanged (10.89 and 9.68). The full-data (no bootstrap) behavioural Q moves
from 32.196 to 28.362 with song and from 12.408 to 12.369 without song. So the typo
inflated the behavioural Q by about a fifth and the headline percentage from 99.2% to
97.0% (with song). Without song the fixed comparison falls to 94.0%, just below the 95%
level; the registered headline uses the with-song comparison only, so this does not change
the grade, but it is the one place where the fix moves a published comparison across a
conventional line.

Neither shifted (noshift arm): acoustic Q 11.28 (with song) and 10.12 (without);
behaviour > acoustic in 988/1000 and 974/1000 draws.

## 3. Scale-free tests (no shift or monotone transform can change them)

Ranks of the 55 call-pair distances (45 without song), the authors' six semantic groups.

| | with song | without song |
|---|---|---|
| E: partial T (rank behaviour ~ rank acoustic + same-meaning) | 19.00 | 13.02 |
| E: exact p over all groupings | 146/69,300 = 0.0021 | 43/12,600 = 0.0034 |
| behaviour AUC (same-meaning pairs closer) | 0.895 (p = 63/69,300) | 0.889 (p = 6/12,600) |
| acoustic AUC | 0.704 (p = 2,348/69,300) | 0.739 (p = 216/12,600) |
| bootstrap draws with behaviour AUC > acoustic AUC | 997/1000 | 968/1000 (7 ties) |
| bootstrap draws with partial T > 0 | 1000/1000 | 1000/1000 |
| Spearman rank correlation behaviour vs acoustic | 0.323 | 0.512 |
| E false-positive rate, 200 no-semantic worlds | 0.030 | 0.055 |
| E power at a one-residual-SD semantic shift | 0.74 | 0.73 |

Same-meaning call pairs are confused by the birds more than their acoustic distance
predicts, by a margin that only 146 of the 69,300 possible groupings of the 11 call types
match or exceed. The test's false-positive rate in calibration worlds is 3%.

## 4. Mechanism forecast (failed)

We expected that adding a constant to every distance would lower a within/across Q
computed after 2-D metric MDS (P14). In our own Q implementation it barely moves: base
7.374, +1 SD 7.437, +2 SD 7.430, +4 SD 7.315; monotone transforms move it more (square
5.927, cube 5.527, exp 5.712). Our Q on the behavioural matrix drops from 19.72 (unshifted)
to 17.95 (shifted as intended; the shift adds 2.72 to every entry). So the typo's effect in
the authors' notebook (-22.9%) is real but our story of why a constant shift matters was
not confirmed by our own demonstration; the difference between the two Q implementations
(MDS settings, diagonal handling) was not isolated.

## 5. Forecasts (Brier 0.2002 over 15)

| id | forecast | prior | outcome |
|---|---|---|---|
| P1 | archive verifies, as-is arm produces Q arrays | 0.80 | yes |
| P2 | as-is reproduces | 0.75 | yes |
| P3 | typo occurs exactly twice | 0.60 | yes |
| P4 | fixed behavioural Q lower than as-is | 0.85 | yes |
| P5 | fixed: behaviour > acoustic in < 95% of draws (song) | 0.45 | no |
| P6 | fixed: mean behavioural Q below acoustic | 0.25 | no |
| P7 | noshift: behaviour > acoustic in < 95% of draws | 0.40 | no |
| P8 | E with song p <= 0.05 | 0.50 | yes |
| P9 | E without song p <= 0.05 | 0.45 | yes |
| P10 | full-data AUC behaviour > acoustic | 0.65 | yes |
| P11 | behaviour AUC > acoustic AUC in >= 95% of draws | 0.35 | yes |
| P12 | E false-positive rate <= 0.07 | 0.85 | yes |
| P13 | E power >= 0.80 | 0.60 | no |
| P14 | +2 SD lowers acoustic Q by >= 25% | 0.75 | no |
| P15 | as-is behavioural distances have a negative entry | 0.50 | no |

We gave the semantic comparison about even odds (P8 0.50, P11 0.35) and it held more
strongly than we expected. As in earlier re-tests, we overrated the chance that a published
verdict would not carry over.

## What this means

The paper's sentence, that birds confuse call types with similar meaning more often than
their acoustic similarity predicts, survives a coding error in its own analysis and two
tests that do not depend on the scale of either distance matrix. The error is real and
inflated the reported behavioural Q by about 23%, so the published Figure 4 numbers should
read 20.33 and 97.0% (with song) and 16.50 and 94.0% (without song).

## Limits

Eleven call types give 55 pairs; the semantic groups are the authors'; the acoustic
distance is the authors' LDA on spectrograms, and a richer acoustic model could absorb
part of the semantic term (not tested). Behavioural and acoustic distances come from
different measurements, so no test makes them fully comparable. The paper's other evidence
(discrimination, reaction times, Figure 3 generalisation) was not re-tested. Carried out by
AI agents working in MV2's name; no human expert has checked it.
