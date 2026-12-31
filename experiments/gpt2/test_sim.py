"""Sanity tests for analog_sim.AnalogLinear (no model download needed). python test_sim.py"""
import math, torch, analog_sim as A
torch.manual_seed(0)
W = torch.randn(256, 1300) * 0.05; b = torch.randn(256) * 0.1; x = torch.randn(64, 1300)
ref = torch.nn.functional.linear(x, W, b)
layer = A.AnalogLinear(torch.nn.Parameter(W), torch.nn.Parameter(b)); layer.name = "default"
nmse = lambda y: ((y - ref) ** 2).mean().item() / (ref ** 2).mean().item()
# 1) ideal path and 16-bit converters reproduce the float result
layer.dac = layer.adc = None; assert nmse(layer(x)) < 1e-12
layer.dac = layer.adc = 16; e16 = nmse(layer(x)); assert e16 < 1e-8, e16
# 2) quantisation noise falls ~6.02 dB per bit (ADC and DAC alike)
for kind in ("adc", "dac"):
    errs = []
    for bits in (4, 5, 6, 7, 8):
        layer.dac = layer.adc = None; setattr(layer, kind, bits); errs.append(nmse(layer(x)))
    slope = [10 * math.log10(errs[i] / errs[i + 1]) for i in range(4)]
    print(kind, "SQNR gain per extra bit (dB):", [round(s, 2) for s in slope]); assert all(4.5 < s < 7.5 for s in slope), slope
# 3) tiling: 1300 inputs = 3 tiles (512+512+276) and each tile is quantised separately -> more ADC error than one big tile would give
assert W.shape[1] > A.TILE
layer.dac = None; layer.adc = 6; tiled = nmse(layer(x))
A.TILE, old = 4096, A.TILE; untiled = nmse(layer(x)); A.TILE = old
print(f"ADC 6 bit: 3 tiles NMSE {tiled:.2e} vs single tile {untiled:.2e}"); assert tiled != untiled
# 4) clip_range quantile on a wide row
a = torch.rand(2, 50257); r = A.clip_range(a, 0.99); assert ((a > r).float().mean(-1) < 0.0105).all()
print("all simulator sanity tests passed")
