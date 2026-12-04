"""Show the top posterior hypotheses for given example sets (diagnostic).
usage: python scripts/diag_posterior.py SCHEME "16,8,2,64" "25,4,36,81" ..."""
import sys
import numpy as np
from oeispilot.bayes import examples_to_multihot
from oeispilot.env import load_env, load_names, mask_to_list

env, names = load_env("complete"), load_names()
sc = sys.argv[1]
S, w = env.prior(sc); idx = np.flatnonzero(env.weights[sc] > 0)
sizes = S.sum(1)
for arg in sys.argv[2:]:
    ex = [int(x) for x in arg.split(",")]
    x = examples_to_multihot([ex])[0].astype(bool)
    ok = (S[:, x]).all(1)
    lp = np.where(ok, np.log(w) - len(ex) * np.log(sizes), -np.inf)
    post = np.exp(lp - np.logaddexp.reduce(lp[ok]))
    print(f"\n== {ex}  ({ok.sum()} consistent sets)")
    for i in np.argsort(-post)[:10]:
        m = mask_to_list(S[i]); a = env.members[idx[i]][0]
        print(f"  {post[i]:.3f} |s|={len(m):3d} {str(m[:16])[:70]:70s} A{a:06d} {names.get(a,'')[:45]}")
