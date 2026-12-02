# zebra-finch-semantic-test results (machine-written)

Headline: SURVIVES_BOTH

## arm asis

```
{
 "song": {
  "n": 1000,
  "beh_q_mean": 26.36657986178123,
  "ac_q_mean": 10.88503117797076,
  "beh_q_2sd": 17.738379666372108,
  "ac_q_2sd": 3.133141415915392,
  "count_beh_gt_ac": 992,
  "p_beh_gt_ac": 0.992
 },
 "nosong": {
  "n": 1000,
  "beh_q_mean": 21.268405681096635,
  "ac_q_mean": 9.679658780638213,
  "beh_q_2sd": 14.820028461283496,
  "ac_q_2sd": 2.856369804945829,
  "count_beh_gt_ac": 979,
  "p_beh_gt_ac": 0.979
 },
 "patch_counts": {
  "behMDSBoot = mds.fit_transform(confMatDist)": 1
 },
 "stubs": [],
 "cells_error": [],
 "n_boot_records": 1000
}
```

## arm fixed

```
{
 "song": {
  "n": 1000,
  "beh_q_mean": 20.327411623228606,
  "ac_q_mean": 10.885031177970758,
  "beh_q_2sd": 11.843476371058863,
  "ac_q_2sd": 3.1331414159153925,
  "count_beh_gt_ac": 970,
  "p_beh_gt_ac": 0.97
 },
 "nosong": {
  "n": 1000,
  "beh_q_mean": 16.503902406487587,
  "ac_q_mean": 9.679658780638212,
  "beh_q_2sd": 9.930657352208124,
  "ac_q_2sd": 2.856369804945829,
  "count_beh_gt_ac": 940,
  "p_beh_gt_ac": 0.94
 },
 "patch_counts": {
  "confMatdist = confMatDist - minval": 2,
  "behMDSBoot = mds.fit_transform(confMatDist)": 1
 },
 "stubs": [],
 "cells_error": [],
 "n_boot_records": 1000
}
```

## arm noshift

```
{
 "song": {
  "n": 1000,
  "beh_q_mean": 26.36657986178123,
  "ac_q_mean": 11.276982531655554,
  "beh_q_2sd": 17.738379666372108,
  "ac_q_2sd": 3.1978368204375798,
  "count_beh_gt_ac": 988,
  "p_beh_gt_ac": 0.988
 },
 "nosong": {
  "n": 1000,
  "beh_q_mean": 21.268405681096635,
  "ac_q_mean": 10.11677147890372,
  "beh_q_2sd": 14.820028461283496,
  "ac_q_2sd": 2.927037396983356,
  "count_beh_gt_ac": 974,
  "p_beh_gt_ac": 0.974
 },
 "patch_counts": {
  "confMatDistAcoust = confMatAcoustLOR - minval": 2,
  "behMDSBoot = mds.fit_transform(confMatDist)": 1
 },
 "stubs": [],
 "cells_error": [],
 "n_boot_records": 1000
}
```

## scale-free

```
{
 "labels": [
  "So",
  "DC",
  "LT",
  "Te",
  "Tu",
  "Th",
  "Ag",
  "Di",
  "Wh",
  "Ne",
  "Be"
 ],
 "semantic_groups": {
  "Contact": [
   "LT",
   "DC",
   "Te"
  ],
  "Alarm": [
   "Tu",
   "Th"
  ],
  "Fight": [
   "Di",
   "Ag"
  ],
  "Bond": [
   "Wh",
   "Ne"
  ],
  "Display": [
   "So"
  ],
  "Hunger": [
   "Be"
  ]
 },
 "idx": [
  6,
  1,
  10,
  3,
  8,
  7,
  0,
  5,
  4,
  2,
  9
 ],
 "with_song": {
  "n_labels": 11,
  "n_pairs": 55,
  "n_same_pairs": 6,
  "n_partitions": 69300,
  "partial_T": 18.996424923391213,
  "partial_p": 0.0021067821067821068,
  "auc_beh": 0.8945578231292517,
  "auc_ac": 0.7040816326530612,
  "spearman_beh_ac": 0.3231601731601732,
  "auc_beh_p": 0.0009090909090909091,
  "auc_ac_p": 0.03388167388167388,
  "calibration": {
   "worlds": 200,
   "sigma_rank": 15.303573133400924,
   "null_fpr_05": 0.03,
   "power_05_delta_sigma": 0.74
  },
  "boot": {
   "n": 1000,
   "auc_beh_median": 0.8741496598639455,
   "auc_ac_median": 0.717687074829932,
   "p_auc_beh_gt_ac": 0.997,
   "p_auc_tie": 0.0,
   "partial_T_median": 18.32645994424215,
   "p_partial_T_gt0": 1.0
  }
 },
 "without_song": {
  "n_labels": 10,
  "n_pairs": 45,
  "n_same_pairs": 6,
  "n_partitions": 12600,
  "partial_T": 13.020863150941317,
  "partial_p": 0.003412698412698413,
  "auc_beh": 0.8888888888888888,
  "auc_ac": 0.7393162393162394,
  "spearman_beh_ac": 0.5119894598155468,
  "auc_beh_p": 0.0004761904761904762,
  "auc_ac_p": 0.017142857142857144,
  "calibration": {
   "worlds": 200,
   "sigma_rank": 11.412364733813918,
   "null_fpr_05": 0.055,
   "power_05_delta_sigma": 0.73
  },
  "boot": {
   "n": 1000,
   "auc_beh_median": 0.8675213675213675,
   "auc_ac_median": 0.7521367521367521,
   "p_auc_beh_gt_ac": 0.968,
   "p_auc_tie": 0.007,
   "partial_T_median": 12.642721021204277,
   "p_partial_T_gt0": 1.0
  }
 },
 "q_demo_acoustic": {
  "base": 7.37436557622594,
  "plus_1sd": 7.436940198665495,
  "plus_2sd": 7.430157011716598,
  "plus_4sd": 7.315470163815395,
  "square": 5.926715933277851,
  "cube": 5.5270755367020525,
  "exp": 5.711599477931519
 },
 "our_q_behaviour": {
  "asis_unshifted": 19.719556631929642,
  "shifted_as_intended": 17.945529834802027,
  "shift_added": 2.723177953359913
 }
}
```

## grade

```
{
 "headline": "SURVIVES_BOTH",
 "predictions": [
  {
   "id": "P1",
   "prior": 0.8,
   "outcome": true
  },
  {
   "id": "P2",
   "prior": 0.75,
   "outcome": true
  },
  {
   "id": "P3",
   "prior": 0.6,
   "outcome": true
  },
  {
   "id": "P4",
   "prior": 0.85,
   "outcome": true
  },
  {
   "id": "P5",
   "prior": 0.45,
   "outcome": false
  },
  {
   "id": "P6",
   "prior": 0.25,
   "outcome": false
  },
  {
   "id": "P7",
   "prior": 0.4,
   "outcome": false
  },
  {
   "id": "P8",
   "prior": 0.5,
   "outcome": true
  },
  {
   "id": "P9",
   "prior": 0.45,
   "outcome": true
  },
  {
   "id": "P10",
   "prior": 0.65,
   "outcome": true
  },
  {
   "id": "P11",
   "prior": 0.35,
   "outcome": true
  },
  {
   "id": "P12",
   "prior": 0.85,
   "outcome": true
  },
  {
   "id": "P13",
   "prior": 0.6,
   "outcome": false
  },
  {
   "id": "P14",
   "prior": 0.75,
   "outcome": false
  },
  {
   "id": "P15",
   "prior": 0.5,
   "outcome": false
  }
 ],
 "brier": 0.2001666666666667
}
```
