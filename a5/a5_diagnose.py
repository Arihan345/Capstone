"""Why do learned preferences lose to hand-set weights on N31 E077? Splits the paired trip differences (learned transferred minus hand-set, corridor F1 at 150 m) by quadrant, trip length, real-road winding and real-road steepness, for all three tiles.
Usage: python a5/a5_diagnose.py"""
import pandas as pd, numpy as np
d = pd.read_csv("a5/results/route_transfer_trips.csv"); A, B = "Learned, transferred from home tile", "Hand-set weights"
key = ["tile", "seed", "quad", "trip"]; a = d[d.method == A].set_index(key); b = d[d.method == B].set_index(key)
p = a[["f150", "km", "bends_real", "grade_real", "len_ratio", "bends_pred"]].join(b[["f150", "len_ratio", "bends_pred"]], rsuffix="_hand"); p["diff"] = p.f150 - p.f150_hand; p = p.reset_index()
p["len_bin"] = pd.cut(p.km, [0, 8, 12, 20], labels=["6-8 km", "8-12 km", "12-20 km"]); p["wind_bin"] = pd.qcut(p.bends_real, 3, labels=["straight", "middle", "winding"], duplicates="drop"); p["steep_bin"] = pd.qcut(p.grade_real, 3, labels=["gentle", "middle", "steep"], duplicates="drop")
out = []
for by in ("quad", "len_bin", "wind_bin", "steep_bin"):
    g = p.groupby(["tile", by], observed=True).agg(n=("diff", "size"), mean_diff=("diff", "mean"), learned_f1=("f150", "mean"), hand_f1=("f150_hand", "mean"), learned_len_ratio=("len_ratio", "mean"), hand_len_ratio=("len_ratio_hand", "mean")).reset_index().rename(columns={by: "group"}); g.insert(1, "split", by); out.append(g)
r = pd.concat(out); r.to_csv("a5/results/diagnose_n31e077.csv", index=False)
pd.set_option("display.width", 200); print(r[r.tile == "N31_E077"].round(3).to_string(index=False))
t = p.groupby("tile").agg(learned_len=("len_ratio", "mean"), hand_len=("len_ratio_hand", "mean"), learned_bends=("bends_pred", "mean"), hand_bends=("bends_pred_hand", "mean"), real_bends=("bends_real", "mean"), real_grade=("grade_real", "mean")); print(t.round(3)); t.to_csv("a5/results/diagnose_tile_summary.csv")
