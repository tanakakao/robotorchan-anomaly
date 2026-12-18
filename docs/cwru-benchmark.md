# CWRU vibration benchmark

Preliminary run: [50214849512](https://github.com/tanakakao/robotorchan-anomaly/actions/runs/50214849512), artifact 17190556992.

| Method | AP | Recall | False alarm fraction |
|---|---:|---:|---:|
| MAD | 1 | 1 | 1 |
| Isolation forest | 1 | 1 | .021097 |
| PCA SPE | 1 | 1 | .978903 |
| PCA T2 | 1 | 1 | .012658 |
| Conditional ridge | 1 | 1 | .894515 |
| Conditional GP z | .997945 | .991549 | .265823 |

Seven test recordings, 592 windows, zero abstentions. This preliminary run
incorrectly declared normal baseline recordings as 12 kHz rather than 48 kHz.
Do not use these results as a validated comparison. The corrected acquisition
specification resamples normal recordings to 12 kHz before feature extraction.

The fixed split trains on normal 0/1 HP, calibrates on 2 HP and evaluates at
3 HP. Windows within recordings are dependent; the single held-out normal
recording cannot establish generalization to independent machines.


## Four held-out load folds

Source: [run 50222131473](https://github.com/tanakakao/robotorchan-anomaly/actions/runs/50222131473),
artifact 17194421050, head f31d172. All 88 evaluations completed.
Unweighted mean across four folds; window-level metrics, alpha 0.05.
Each cell is AP / recall / false alarm fraction.

| Method | Base features | Bearing features added |
|---|---|---|
| MAD | 1 / 1 / .5127 | 1 / 1 / .5127 |
| Isolation forest | .9998 / 1 / .2119 | 1 / 1 / .0508 |
| PCA SPE | .9989 / .9951 / .4364 | 1 / 1 / .5127 |
| PCA T2 | 1 / 1 / .4568 | 1 / 1 / .2585 |
| Conditional ridge | .9878 / .9041 / .4914 | .9921 / .9414 / .5541 |
| Conditional GP z | .9987 / .9456 / .2542 | .9952 / .9336 / .2712 |
| Load GP | 1 / 1 / .2500 | 1 / 1 / .2712 |
| Matched load GP | 1 / 1 / .2500 | 1 / 1 / .2627 |
| Multitask NIS | 1 / 1 / .4267 | 1 / 1 / .4353 |
| Heteroskedastic GP | 1 / 1 / .2669 | 1 / 1 / .2669 |
| Physics mean GP | 1 / 1 / .0551 | 1 / 1 / .0551 |

All abstention fractions were zero. Physics mean GP improved over the matched
independent GP on this exploratory benchmark; bearing-feature isolation forest
had the lowest mean false alarm fraction. Neither multitask nor heteroskedastic
modeling improved the matched GP here. Physics mean GP also differs in outcome
transform and mean parameterization, so this is not a pure mean-function ablation.
Nominal speeds and bearing orders are assumptions; windows and folds are not
independent equipment trials. No test-driven selection is a validated deployment
recommendation. Independent machines and prospective validation remain necessary.

## Multi-fidelity extension

Source: [run 50252443052](https://github.com/tanakakao/robotorchan-anomaly/actions/runs/50252443052),
artifact 17207051341, results.json. Four held-out load folds, unweighted means.
All three models achieved recall 1 in both feature configurations.

| Model | Base false alarm fraction | Bearing-feature false alarm fraction |
|---|---:|---:|
| Matched GP | .2500 | .2627 |
| Physics mean GP | .0551 | .0551 |
| Multi-fidelity GP | .2500 | .2585 |

At load zero, matched and multi-fidelity GP flagged every normal window;
physics mean GP flagged none. The low-fidelity surrogate is fitted from normal
training recordings, not independent simulation data. This experiment does not
establish that multi-fidelity learning with a validated simulator is ineffective.
