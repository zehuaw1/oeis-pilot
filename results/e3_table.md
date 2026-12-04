Human split-half matrix r = 0.979 (Spearman-Brown 0.989); same-parity pairs only: 0.706

| matrix | off-diag r vs human | r, same-parity pairs | r, cross-parity pairs | overlap k=1 | k=3 | k=5 | k=10 |
|---|---|---|---|---|---|---|---|
| env C (per_set, normalized) | 0.599 | 0.233 | 0.233 | 0.00 | 0.57 | 0.55 | 0.38 |
| OEIS-Bayes per_set: co-generalization | 0.777 | 0.287 | 0.373 | 0.01 | 0.67 | 0.46 | 0.49 |
| env C (log_count, normalized) | 0.594 | 0.235 | 0.234 | 0.00 | 0.57 | 0.55 | 0.38 |
| OEIS-Bayes log_count: co-generalization | 0.771 | 0.298 | 0.380 | 0.01 | 0.67 | 0.46 | 0.50 |
| env C (cited, normalized) | 0.515 | 0.199 | 0.210 | 0.00 | 0.54 | 0.50 | 0.33 |
| OEIS-Bayes cited: co-generalization | 0.746 | 0.249 | 0.377 | 0.00 | 0.64 | 0.44 | 0.45 |
| math rules: co-generalization | 0.970 | 0.452 | 0.405 | 0.99 | 0.66 | 0.59 | 0.56 |
| Tenenbaum baseline (phase 1): co-generalization | 0.788 | 0.452 | 0.471 | 0.00 | 0.65 | 0.60 | 0.54 |
| OEIS per_set + int(0.12, E1 dev-fit): co-generalization | 0.768 | 0.310 | 0.419 | 0.01 | 0.66 | 0.56 | 0.48 |

| # | human eigvec (frac var) | best features (R^2) | proj. on OEIS-Bayes top-20 | proj. on env C top-20 | env per_set eigvec | env cited eigvec |
|---|---|---|---|---|---|---|
| 1 | 0.402 | parity(0.99) + primes(0.30) | 0.99 | 0.98 | magnitude(0.49) + log_n(0.43) | primes(0.59) + parity(0.36) |
| 2 | 0.167 | mod5(0.28) + magnitude(0.25) | 0.99 | 0.99 | primes(0.83) + parity(0.63) | primes(0.87) + parity(0.51) |
| 3 | 0.050 | mod5(0.97) + primes(0.04) | 0.85 | 0.88 | log_n(0.66) + magnitude(0.64) | mod4(0.23) + powers(0.20) |
| 4 | 0.032 | magnitude(0.92) + log_n(0.74) | 0.54 | 0.67 | parity(0.24) + log_n(0.23) | log_n(0.47) + magnitude(0.44) |
| 5 | 0.022 | mod5(0.44) + lastdigit(0.37) | 0.54 | 0.20 | mod4(0.38) + mod3(0.23) | log_n(0.21) + magnitude(0.21) |
| 6 | 0.018 | mod5(0.53) + lastdigit(0.37) | 0.80 | 0.33 | squares(0.34) + mod3(0.29) | mod3(0.39) + powers(0.15) |
| 7 | 0.017 | mod5(0.59) + lastdigit(0.25) | 0.58 | 0.35 | mod3(0.66) + mod4(0.15) | mod3(0.24) + squares(0.08) |
| 8 | 0.015 | magnitude(0.37) + mod5(0.30) | 0.50 | 0.33 | mod5(0.40) + mod3(0.20) | mod3(0.17) + mod5(0.05) |
| 9 | 0.014 | mod5(0.51) + lastdigit(0.33) | 0.56 | 0.22 | mod4(0.25) + mod5(0.25) | mod4(0.10) + mod5(0.08) |
| 10 | 0.013 | lastdigit(0.61) + mod5(0.14) | 0.71 | 0.23 | mod4(0.18) + mod5(0.05) | mod4(0.44) + mod5(0.13) |
