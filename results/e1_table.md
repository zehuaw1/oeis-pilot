| model | test mean r [95% CI] | test pooled r | test LL (noise e) | all-255 mean r | #undef (all) |
|---|---|---|---|---|---|
| intervals_only | 0.098 [0.070, 0.127] | 0.065 | -0.6729 (e=0.63) | 0.086 [0.067, 0.106] | 177 |
| math | no intervals | 0.578 [0.520, 0.633] | 0.614 | -0.5905 (e=0.46) | 0.574 [0.533, 0.611] | 40 |
| math | intervals lam=0.5 | 0.581 [0.527, 0.634] | 0.607 | -0.5863 (e=0.46) | 0.568 [0.530, 0.602] | 33 |
| math | intervals lam fitted=0.08 | 0.605 [0.550, 0.655] | 0.633 | -0.5820 (e=0.45) | (fitted) | 33 |
| oeis_per_set | no intervals | 0.428 [0.395, 0.462] | 0.368 | -0.6086 (e=0.43) | 0.436 [0.412, 0.458] | 0 |
| oeis_per_set | intervals lam=0.5 | 0.430 [0.396, 0.463] | 0.362 | -0.6094 (e=0.45) | 0.432 [0.408, 0.455] | 0 |
| oeis_per_set | intervals lam fitted=0.12 | 0.439 [0.407, 0.472] | 0.374 | -0.6078 (e=0.43) | (fitted) | 0 |
| oeis_log_count | no intervals | 0.427 [0.393, 0.462] | 0.367 | -0.6087 (e=0.44) | 0.434 [0.410, 0.456] | 0 |
| oeis_log_count | intervals lam=0.5 | 0.429 [0.395, 0.464] | 0.362 | -0.6093 (e=0.45) | 0.431 [0.406, 0.454] | 0 |
| oeis_log_count | intervals lam fitted=0.12 | 0.438 [0.406, 0.472] | 0.373 | -0.6079 (e=0.44) | (fitted) | 0 |
| oeis_cited | no intervals | 0.430 [0.391, 0.471] | 0.372 | -0.6091 (e=0.44) | 0.435 [0.407, 0.460] | 0 |
| oeis_cited | intervals lam=0.5 | 0.436 [0.396, 0.475] | 0.371 | -0.6094 (e=0.46) | 0.434 [0.407, 0.460] | 0 |
| oeis_cited | intervals lam fitted=0.12 | 0.442 [0.405, 0.482] | 0.379 | -0.6080 (e=0.44) | (fitted) | 0 |

| paired contrast on test (per-set r) | mean [95% CI] |
|---|---|
| math+int(fit) - oeis_per_set (no int) | 0.177 [0.134, 0.217] |
| oeis_per_set+int(fit) - oeis_per_set | 0.011 [0.001, 0.021] |
| math+int(fit) - oeis_per_set+int(fit) | 0.165 [0.125, 0.205] |
| math (no int) - oeis_per_set (no int) | 0.150 [0.104, 0.194] |
| math+int0.5 - oeis_per_set+int0.5 | 0.151 [0.110, 0.193] |
| math - oeis_per_set (no int), math-defined test sets only | 0.240 [0.207, 0.272] |
| n_test_sets_math_undefined | 23 |
