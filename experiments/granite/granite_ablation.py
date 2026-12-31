"""Is one layer responsible? 6-bit converters everywhere, with chosen layers made exact (fully digital) or given more
digital channels. The key cases are repeated in fp32 to rule out fp16 overflow. Uses the per-layer allocations saved by
the control runs (ablation_ks.json)."""
import json, os
import granite_common as G
import granite_outlier_alloc as A
import granite_controls as C

HOT, OTHER = "b6.o_proj", "b5.o_proj"


def configs(L, per):
    """name -> {layer key: channel count, or None for an exact digital layer}."""
    u = {l.key: A.n_digital(l, 0.01) for l in L}
    hot = next(l for l in L if l.key == HOT)
    cfg = {"uniform1": u,
           "uniform1_hot_digital": {**u, HOT: None},
           "uniform1_hot_8pct": {**u, HOT: A.n_digital(hot, 0.08)},
           "uniform1_other_digital": {**u, OTHER: None},
           "uniform0_hot_digital": {**{l.key: 0 for l in L}, HOT: None},
           "only_hot_analog": {**{l.key: None for l in L}, HOT: A.n_digital(hot, 0.01)}}
    if per:
        cfg["per_layer1"] = per
        cfg["per_layer1_hot_back_to_1pct"] = {**per, HOT: A.n_digital(hot, 0.01)}
    return cfg


def mac_frac(L, ks):
    total = sum(l.n_in * l.n_out for l in L)
    return sum((l.n_in if ks[l.key] is None else ks[l.key]) * l.n_out for l in L) / total


def run(model, L, train_ids, test_ids, variant, per, outdir="results"):
    os.makedirs(outdir, exist_ok=True)
    A.calibrate(model, L, train_ids)
    cfg = configs(L, per)
    for dtype, names in (("fp16", list(cfg)), ("fp32", ["uniform1", "uniform1_hot_digital", "per_layer1"])):
        if dtype == "fp32":
            model.float()
            G.free()
        ideal = None
        for name in ["ideal"] + [n for n in names if n in cfg]:
            ks = cfg.get(name)
            for l in L:
                l.bits, l.k = (None, 0) if ks is None or ks[l.key] is None else (6, ks[l.key])
            nll = C.window_nll(model, test_ids)
            ppl, lo, hi, ppl16 = C.summary(nll)
            ideal = ppl if name == "ideal" else ideal
            row = dict(variant=variant, dtype=dtype, config=name, ppl=round(ppl, 3), lo=round(lo, 3), hi=round(hi, 3),
                       ppl16=round(ppl16, 3), rel=round(ppl / ideal, 4), mac_frac=round(mac_frac(L, ks), 6) if ks else 0,
                       bad_windows=sum(v != v or v == float("inf") for v in nll))
            G.log_row(os.path.join(outdir, "abl.csv"), row)
            print("ABL," + ",".join(str(v) for v in row.values()), flush=True)
    for l in L:
        l.bits, l.k = None, 0
