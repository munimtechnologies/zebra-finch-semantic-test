# zebra-finch-semantic-test

A pre-registered re-test of the "semantic magnet" comparison in Elie et al. 2025, *Science*
389:1210 ("Categorical and semantic perception of the meaning of call types in zebra
finches"), run on the authors' own public code and data.

**Status: graded 2026-12-02. Headline SURVIVES_BOTH.** The authors' Figure 4 numbers
reproduce exactly (behavioural Q 26.37 vs acoustic 10.89, behaviour larger in 992 of 1,000
bootstrap draws). A one-letter variable typo in the bootstrap (the behavioural matrix never
receives the shift the acoustic matrix gets) inflated the behavioural Q by about 23%; with
it fixed the comparison still holds (20.33 vs 10.89, 970 of 1,000 draws; without song
16.50 vs 9.68, 940 of 1,000). Two tests that do not depend on the scale of either distance
matrix also support the claim: same-meaning call pairs are closer in behaviour than their
acoustic distance predicts (exact p = 146/69,300 = 0.0021 over every possible grouping of
the 11 call types; 0.0034 without song; calibrated false-positive rate 3%).

- [READING-ZF.md](READING-ZF.md): the hand-checked grading, every number from `results/`.
- [PREREG.md](PREREG.md): the plan, registered 2026-11-25 before any data file was opened.
- `results/`: raw job outputs, unchanged (results.json, grade.json, load_report.json,
  download_manifest.json, RESULTS-ZF.md).
- `zf_semantic.py`: `fetch` downloads and md5-checks Zenodo record 15795568 (v3.0, commit
  4a3c6ef); `run` executes the three notebook arms and the scale-free tests.
- `test_zf_semantic.py`: unit tests (numpy only) on synthetic data with known answers.
- `test_reading_zf.py`: stdlib checks that READING-ZF.md matches `results/`.

```
pip install numpy==1.26.2 scipy==1.11.4 pandas==2.1.4 scikit-learn==1.2.2 \
    matplotlib==3.8.0 seaborn==0.12.2 statsmodels==0.14.1 h5py==3.10.0
python -m unittest -v test_zf_semantic
python zf_semantic.py fetch --data-dir DATA --out-dir OUT
python zf_semantic.py run --data-dir DATA --out-dir OUT
python -m unittest -v test_reading_zf
```

The study does not test the paper's other evidence (call-type discrimination, reaction
times, or the generalisation experiment of Figure 3).

The data and the original code are the authors' (CC BY 4.0) and are not redistributed
here. This repository's code is Apache-2.0; text CC BY 4.0. MV2, Munim, Inc.,
mv2@munimtech.com. Made with AI agents working in MV2's name; no human expert has checked
it yet.
