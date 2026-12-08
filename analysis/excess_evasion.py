"""Excess-evasion decomposition from jpeg_sweep.json: what survives compression
versus what compression itself destroys. Pure CPU, seconds."""
import json
import sys

d = json.load(open(sys.argv[1] if len(sys.argv) > 1 else "../results/jpeg_sweep.json"))
out = {}
for q in sorted(d, key=int, reverse=True):
    for det, v in d[q].items():
        if not isinstance(v, dict) or 'ev_adv' not in v:
            continue
        out.setdefault(det, {})[q] = {
            "ev_adv": v["ev_adv"],
            "ev_compression_only": v["ev_clean"],
            "excess": round(v["ev_adv"] - v["ev_clean"], 3),
        }
json.dump(out, open("../results/excess_evasion.json", "w"), indent=1)
print("excess evasion at q85:")
for det in out:
    if "85" in out[det]:
        print(f"  {det:16s} {out[det]['85']['excess']:+.2f}")
