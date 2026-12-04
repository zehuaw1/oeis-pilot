"""Wording pilot for e10: which intro wordings keep Haiku generalising? 55 one-example sets x 2 reps, direct
(+ 1 rep think for selected). Output data/e10_sampling/wording_pilot.jsonl."""
import hashlib, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))
import harness as h
from common import ROOT, human_curves

P = "You are taking part in a psychology experiment on how people learn concepts.\n\n"
HID = "has a hidden set of numbers between 1 and 100, defined by some concept or rule. "
GUESS = "Give your best guess about the concept, even though you cannot be certain.\n\n"
V = {
  "v_base":       P + "A computer program " + HID + "It picked these random examples from the set: {examples}\n\n",
  "v_teach_min":  P + "A teacher " + HID + "The teacher picked these examples from the set: {examples}\n\n",
  "v_teach_help": h.INTROS["teacher"],
  "v_rand_min":   P + "A computer program " + HID + "It picked these examples from the set uniformly at random: {examples}\n\n",
  "v_rand_full":  h.INTROS["random"],
  "v_teach_help_g": h.INTROS["teacher"] + GUESS,
  "v_rand_full_g":  h.INTROS["random"] + GUESS,
}
h.INTROS.update(V)
h.COND_HASH.update({c: hashlib.sha256((t + h.ASK_LIST).encode()).hexdigest()[:12] for c, t in V.items()})
H, _ = human_curves(); singles = sorted(s for s in H if len(s) == 1)
J = []
for rep in range(2):
    for c in V:
        for s in singles:
            J.append((f"{c}:{s[0]}|list|direct|{rep}", list(s), "list", "direct", c))
for c in ("v_teach_help", "v_rand_full", "v_teach_help_g", "v_rand_full_g"):
    for s in singles:
        J.append((f"{c}:{s[0]}|list|think|0", list(s), "list", "think", c))
h.run_jobs(J, ROOT / "data/e10_sampling/wording_pilot.jsonl", workers=12)
