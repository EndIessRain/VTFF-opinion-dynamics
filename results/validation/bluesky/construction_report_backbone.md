# Bluesky v1.6 backbone construction report

This report contains construction metrics only. No model output was inspected during selection.
The preregistered gate is mean degree in [6, 16] and stance-user coverage >=60%.

## bluesky2024_backbone

Selected construction: `top_k_union`; k=12. N=7,752, E=77,533, mean degree=20.0034, LCC fraction=1.0000, stance coverage=0.9663, gamma=0.875147.

| w | N | E | mean degree | LCC fraction | stance coverage |
|---:|---:|---:|---:|---:|---:|
| 2 | 7122 | 224414 | 63.0199 | 0.9992 | 0.8878 |
| 3 | 6494 | 146068 | 44.9855 | 0.9983 | 0.8095 |
| 4 | 5928 | 108452 | 36.5897 | 0.9981 | 0.7390 |
| 5 | 5474 | 86185 | 31.4889 | 0.9964 | 0.6824 |
| 6 | 5067 | 71370 | 28.1705 | 0.9969 | 0.6316 |
| 7 | 4665 | 60615 | 25.9871 | 0.9966 | 0.5815 |

## bluesky2024_like_backbone

Selected construction: `top_k_union`; k=12. N=7,959, E=83,758, mean degree=21.0474, LCC fraction=1.0000, stance coverage=0.9921, gamma=0.920822.

| w | N | E | mean degree | LCC fraction | stance coverage |
|---:|---:|---:|---:|---:|---:|
| 2 | 7807 | 551378 | 141.2522 | 1.0000 | 0.9732 |
| 3 | 7594 | 363902 | 95.8393 | 0.9995 | 0.9466 |
| 4 | 7397 | 283904 | 76.7619 | 0.9995 | 0.9221 |
| 5 | 7188 | 231261 | 64.3464 | 0.9986 | 0.8960 |
| 6 | 7012 | 197351 | 56.2895 | 0.9983 | 0.8741 |
| 7 | 6805 | 171419 | 50.3803 | 0.9968 | 0.8483 |
| 8 | 6610 | 152114 | 46.0254 | 0.9955 | 0.8240 |
| 9 | 6463 | 136362 | 42.1977 | 0.9954 | 0.8057 |
| 10 | 6278 | 123471 | 39.3345 | 0.9952 | 0.7826 |
| 11 | 6114 | 112936 | 36.9434 | 0.9951 | 0.7622 |
| 12 | 5954 | 104094 | 34.9661 | 0.9950 | 0.7422 |
| 13 | 5810 | 96540 | 33.2324 | 0.9949 | 0.7243 |
| 14 | 5656 | 90058 | 31.8451 | 0.9935 | 0.7051 |
| 15 | 5512 | 84241 | 30.5664 | 0.9930 | 0.6871 |
| 16 | 5367 | 79132 | 29.4884 | 0.9910 | 0.6690 |
| 17 | 5206 | 74524 | 28.6300 | 0.9895 | 0.6490 |
| 18 | 5056 | 70349 | 27.8279 | 0.9885 | 0.6303 |
| 19 | 4904 | 66672 | 27.1909 | 0.9881 | 0.6113 |
| 20 | 4792 | 63366 | 26.4466 | 0.9887 | 0.5974 |

## Amendment (v1.7)

This construction-side amendment was published before any backbone-model simulation. The v1.6 F1 backbone matrix was never started, and no model output was inspected while selecting k.

For each weighted graph, top-k neighbor unions were scanned only at k=4..12. Edges were ranked by descending aggregate weight and then by deterministic node ID. The selected setting is the largest k whose LCC has mean degree in [6,16] and stance coverage >=60%.

### bluesky2024_backbone

| k | N | E | mean degree | LCC fraction | stance coverage | eligible |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 7752 | 28486 | 7.3493 | 1.0000 | 0.9663 | yes |
| 5 | 7752 | 35114 | 9.0593 | 1.0000 | 0.9663 | yes |
| 6 | 7752 | 41571 | 10.7252 | 1.0000 | 0.9663 | yes |
| 7 | 7752 | 47847 | 12.3444 | 1.0000 | 0.9663 | yes |
| 8 | 7752 | 54028 | 13.9391 | 1.0000 | 0.9663 | yes |
| 9 | 7752 | 60064 | 15.4964 | 1.0000 | 0.9663 | yes |
| 10 | 7752 | 65963 | 17.0183 | 1.0000 | 0.9663 | no |
| 11 | 7752 | 71796 | 18.5232 | 1.0000 | 0.9663 | no |
| 12 | 7752 | 77533 | 20.0034 | 1.0000 | 0.9663 | no |

Selected largest eligible k: **9**. Final N=7,752, E=60,064, mean degree=15.4964, stance coverage=0.9663, gamma=0.677967.

### bluesky2024_like_backbone

| k | N | E | mean degree | LCC fraction | stance coverage | eligible |
|---:|---:|---:|---:|---:|---:|---|
| 4 | 7959 | 29396 | 7.3869 | 1.0000 | 0.9921 | yes |
| 5 | 7959 | 36453 | 9.1602 | 1.0000 | 0.9921 | yes |
| 6 | 7959 | 43398 | 10.9054 | 1.0000 | 0.9921 | yes |
| 7 | 7959 | 50307 | 12.6415 | 1.0000 | 0.9921 | yes |
| 8 | 7959 | 57122 | 14.3541 | 1.0000 | 0.9921 | yes |
| 9 | 7959 | 63867 | 16.0490 | 1.0000 | 0.9921 | no |
| 10 | 7959 | 70557 | 17.7301 | 1.0000 | 0.9921 | no |
| 11 | 7959 | 77196 | 19.3984 | 1.0000 | 0.9921 | no |
| 12 | 7959 | 83758 | 21.0474 | 1.0000 | 0.9921 | no |

Selected largest eligible k: **8**. Final N=7,959, E=57,122, mean degree=14.3541, stance coverage=0.9921, gamma=0.627990.
