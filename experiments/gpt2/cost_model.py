"""Per-layer analog energy / area for GPT2_small on HARP's ACIM, with per-layer converter bits.

Built on HARP's own per-layer numbers (results/harp_layer_table.csv: latency + power per layer at 8-bit converters)
and the converter scaling in converter_model.py. HARP itself only accepts ONE global converter setting; this model
is what lets us evaluate per-layer mixes, and it is validated against HARP at every uniform setting (see validate()).

  E_layer(a,d) = c * P_layer * lat_layer * ( KAPPA * f_energy(a,d) + (1-KAPPA) )
  P_layer = 0.07 W * rows*cols/512^2 (HARP's utilisation-weighted tile power, exact for every layer in the table)
  KAPPA   = share of HARP's analog energy that scales with tile power x time (fitted: 0.7716; the rest is PPU/residual energy)
  area    = sum_l (tiles_l / 8 tiers) * 1.5 mm^2 * f_area(a,d)     (heterogeneous-tile assumption: layers sharing a physical
                                                                    tile share its converters; we assume tiles are specialised per layer)
"""
import csv, os
import converter_model as cm

HERE = os.path.dirname(os.path.abspath(__file__))
A_FIT = 0.7716      # share of HARP's TOTAL analog energy that scales with tile power x time (fitted on one HARP point, predicts the rest)
TILE_AREA, TIERS = 1.5, 8
KIND = {"qkv": "fc1", "proj": "fc2", "fc1": "fc3", "fc2": "fc4", "lm_head": "fc5"}      # ours -> HARP layer name
_T = {}
for r in csv.DictReader(open(os.path.join(HERE, "results", "harp_layer_table.csv"))):
    _T.setdefault((int(r["ffn"]), r["kind"]), []).append((float(r["latency_ms"]), float(r["power_W"])))


def _lat_pow(ffn, kind):
    v = _T[(ffn, KIND[kind])]; return v[0]


def layers(ffn_widths, d=768, vocab=50257):
    """name -> dict(rows, cols, tiles, base_energy) at 8-bit converters, arbitrary per-block FFN widths in {3072,2304,1536,768}."""
    L = {}
    for b, f in enumerate(ffn_widths):
        for kind, shape in (("qkv", (d, 3 * d)), ("proj", (d, d)), ("fc1", (d, f)), ("fc2", (f, d))):
            lat, pw = _lat_pow(f if kind in ("fc1", "fc2") else 3072, kind)
            L[f"b{b}.{kind}"] = dict(rows=shape[0], cols=shape[1], tiles=cm.tiles(*shape), e8=lat * pw)
    lat, pw = _lat_pow(3072, "lm_head")
    L["lm_head"] = dict(rows=d, cols=vocab, tiles=cm.tiles(d, vocab), e8=lat * pw)
    return L


# calibration constant: HARP analog energy [mJ] at FFN 3072, 8-bit  /  sum(P*lat over ALL layers incl. residual PPU layers)
_base_all = sum(l * p for (f, k), v in _T.items() if f == 3072 for (l, p) in v)
C = 1.807393 / _base_all
_resid = {f: sum(l * p for (ff, k), v in _T.items() if ff == f and k.startswith("residual") for (l, p) in v) for f in (3072, 2304, 1536, 768)}





def scale(a, d, p=cm.DEFAULT, kappa=None):
    kappa = KAPPA if kappa is None else kappa
    return kappa * cm.factors(a, d, p)["energy"] + (1 - kappa)


KAPPA = A_FIT * _base_all / (_base_all - _resid[3072])


def analog_energy_mJ(ffn_widths, bits, p=cm.DEFAULT, kappa=None):
    """bits: {layer: (adc, dac)} (missing = (8, 8)). Returns analog ACIM energy in mJ (HARP units)."""
    L = layers(ffn_widths)
    e = sum(v["e8"] * scale(*bits.get(n, (8, 8)), p, kappa) for n, v in L.items())
    return C * (e + _resid[max(set(ffn_widths), key=ffn_widths.count)])


def analog_area_mm2(ffn_widths, bits, p=cm.DEFAULT):
    L = layers(ffn_widths)
    return sum(v["tiles"] / TIERS * TILE_AREA * cm.factors(*bits.get(n, (8, 8)), p)["area"] for n, v in L.items())


def validate():
    """Overlay vs HARP at uniform settings. Prints relative error of analog energy."""
    import csv as _c
    rows = list(_c.DictReader(open(os.path.join(HERE, "results", "harp_converter_check.csv"))))
    base = [r for r in rows if r["ffn"] == "3072" and r["adc"] == "8" and r["dac"] == "8"][0]
    out = []
    for r in rows:
        if r["ffn"] == "3072":
            pred = analog_energy_mJ([3072] * 12, {n: (int(r["adc"]), int(r["dac"])) for n in layers([3072] * 12)})
            out.append((f"ffn3072 adc{r['adc']} dac{r['dac']}", float(r["analog_energy_mJ"]), pred))
    for r in _c.DictReader(open(os.path.join(HERE, "..", "harp", "results", "harp_sweep.csv"))):
        if r["precision_bits"] == "8":
            f = int(r["ffn_width"]); out.append((f"ffn{f} 8/8", float(r["analog_energy_mJ"]), analog_energy_mJ([f] * 12, {})))
    return out


if __name__ == "__main__":
    for name, harp, pred in validate():
        print(f"{name:20s} HARP {harp:.4f} mJ | overlay {pred:.4f} mJ | err {100 * (pred / harp - 1):+.1f}%")
    print("tiles", {f: sum(v["tiles"] for v in layers([f] * 12).values()) for f in (3072, 2304, 1536, 768)})
    print("area (right-sized analog) 8/8:", {f: round(analog_area_mm2([f] * 12, {}), 1) for f in (3072, 768)})
