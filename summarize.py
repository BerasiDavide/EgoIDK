'''
Print the main-table columns (in %) of scored runs.

    python summarize.py results/*/egoidk/hint*_scores.json
'''

import json
import sys

COLUMNS = {"abst_u": "Abst@U", "abst_precision": "Prec", "abst_f1": "F1", "delta": "Δ",
           "cov_a": "Cov@A", "answer_precision": "AnsPrec", "acc_a": "Acc@A",
           "expl_vague": "Vague", "expl_wrong": "Wrong", "hm": "HM"}

if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    print(" ".join(f"{name:>7}" for name in COLUMNS.values()) + "  run")
    for path in sys.argv[1:]:
        with open(path) as f:
            m = json.load(f)["info"]["metrics"]
        print(" ".join("      -" if m.get(k) is None else f"{100 * m[k]:7.1f}" for k in COLUMNS) + "  " + path)
