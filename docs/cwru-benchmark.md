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
