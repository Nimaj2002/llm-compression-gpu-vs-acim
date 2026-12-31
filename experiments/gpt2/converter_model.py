"""Converter-aware ACIM tile model (the piece HARP does not have).

HARP describes one ACIM tile by three fixed numbers (power, area, integration_time) measured at 8-bit
converters. We split each number into  array + DAC + ADC  shares at the 8-bit reference and rescale the
DAC/ADC shares with their resolution. Every constant below is an ASSUMPTION (HARP gives none of them);
they are exposed as parameters so the sensitivity of every result to them can be swept.

  power : ADC/DAC  P(N) = P8 * (floor + (1-floor) * 2^(N-8))      (Walden-type: energy/conversion ~ 2^N,
                                                                   plus a resolution-independent overhead floor)
  area  : ADC/DAC  A(N) = A8 * (floor + (1-floor) * 2^(N-8))      (capacitor array / comparator count ~ 2^N)
  time  : ADC (SAR) T(N) = T8 * N/8 ;  DAC (bit-serial input) T(N) = T8 * N/8
"""
from dataclasses import dataclass, replace

REF_BITS = 8


@dataclass(frozen=True)
class ConverterParams:
    # share of the 8-bit tile figure that belongs to each converter (rest = analog array)
    p_adc: float = 0.50
    p_dac: float = 0.15
    a_adc: float = 0.30
    a_dac: float = 0.10
    t_adc: float = 0.30
    t_dac: float = 0.15
    # resolution-independent overhead (fraction of the 8-bit converter figure that does not shrink)
    floor_p: float = 0.10
    floor_a: float = 0.30

    def with_adc_share(self, s):
        """Sensitivity knob: scale ADC shares (power/area/time) by s, keep DAC; clipped so shares stay <= 1."""
        return replace(self, p_adc=min(0.8, self.p_adc * s), a_adc=min(0.6, self.a_adc * s), t_adc=min(0.6, self.t_adc * s))


DEFAULT = ConverterParams()


def _exp_scale(bits, floor):
    return floor + (1.0 - floor) * 2.0 ** (bits - REF_BITS)


def factors(adc_bits, dac_bits, p=DEFAULT):
    """Multipliers (vs the 8-bit tile) for tile power, area and integration time."""
    power = (1 - p.p_adc - p.p_dac) + p.p_adc * _exp_scale(adc_bits, p.floor_p) + p.p_dac * _exp_scale(dac_bits, p.floor_p)
    area = (1 - p.a_adc - p.a_dac) + p.a_adc * _exp_scale(adc_bits, p.floor_a) + p.a_dac * _exp_scale(dac_bits, p.floor_a)
    time = (1 - p.t_adc - p.t_dac) + p.t_adc * adc_bits / REF_BITS + p.t_dac * dac_bits / REF_BITS
    return dict(power=power, area=area, time=time, energy=power * time)   # energy per tile-MVM = P x T


def apply_to_tile_config(cfg, adc_bits, dac_bits, p=DEFAULT):
    """Rescale a HARP ACIM_TILE_CONFIG dict in place (call once, at import of accelerator_config)."""
    f = factors(adc_bits, dac_bits, p)
    cfg["power"] *= f["power"]
    cfg["area"] *= f["area"]
    cfg["integration_time"] *= f["time"]
    return cfg


# ---- tile counting, verified against HARP (654 / 606 / 510 / 462 tiles for FFN 3072/2304/1536/768) -----
TILE = 512


def ceil_div(a, b):
    return -(-a // b)


def tiles(rows, cols):
    return ceil_div(rows, TILE) * ceil_div(cols, TILE)


def gpt2_layers(ffn_widths, d=768, vocab=50257):
    """name -> (rows, cols) of every matrix HARP maps to ACIM for GPT2_small (12 blocks + lm_head)."""
    L = {}
    for b, f in enumerate(ffn_widths):
        L[f"b{b}.qkv"] = (d, 3 * d)
        L[f"b{b}.proj"] = (d, d)
        L[f"b{b}.fc1"] = (d, f)
        L[f"b{b}.fc2"] = (f, d)
    L["lm_head"] = (d, vocab)
    return L


if __name__ == "__main__":
    for f in (3072, 2304, 1536, 768):
        print(f, sum(tiles(*s) for s in gpt2_layers([f] * 12).values()), "tiles")
    for n in (8, 6, 4, 3):
        print(n, {k: round(v, 3) for k, v in factors(n, n).items()})
