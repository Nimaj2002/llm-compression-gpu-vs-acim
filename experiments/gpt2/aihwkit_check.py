"""Cross-check ONE GPT-2 layer: my converter simulator vs AIHWKit (TorchInferenceRPUConfig, noise off, same DAC/ADC resolution).
UNTESTED: AIHWKit could not be installed on the dev machine (no wheel -> CMake build failed), so the AIHWKit calls below follow its documented
API from memory and may need small edits. Exits cleanly if AIHWKit is missing. Compares NMSE vs the float layer at 8/6/4 bits; the two use
different range policies, so expect the same TREND (error ~4x per 1 bit lost), not identical numbers."""
import sys, torch
try:
    from aihwkit.nn import AnalogLinear as AIHLinear
    from aihwkit.simulator.configs import TorchInferenceRPUConfig
except Exception as e:
    print("AIHWKit not available -> cross-check skipped:", repr(e)); sys.exit(0)
import analog_sim as A
dev = "cuda" if torch.cuda.is_available() else "cpu"
m, L = A.load_model(dev); d = A.Data(1)
lay = L["b5.fc1"]; xs = []
h = lay.register_forward_hook(lambda mod, i, o: xs.append(i[0].detach())); 
with torch.no_grad(): m(d.w.to(dev))
h.remove(); x = xs[0].reshape(-1, lay.weight.shape[1])[:512]
ref = torch.nn.functional.linear(x, lay.weight, lay.bias); nmse = lambda y: ((y - ref) ** 2).mean().item() / (ref ** 2).mean().item()
print(f"{'bits':>4} | {'mine (DAC=ADC)':>15} | {'AIHWKit':>10}")
for bits in (8, 6, 4):
    lay.dac = lay.adc = bits; mine = nmse(lay(x)); lay.dac = lay.adc = None
    try:
        rpu = TorchInferenceRPUConfig()
        rpu.forward.inp_res = 1.0 / (2 ** bits - 2); rpu.forward.out_res = 1.0 / (2 ** bits - 2)
        rpu.forward.inp_noise = 0.0; rpu.forward.out_noise = 0.0; rpu.forward.w_noise = 0.0
        rpu.mapping.max_input_size = 512; rpu.mapping.max_output_size = 0
        al = AIHLinear(lay.weight.shape[1], lay.weight.shape[0], bias=True, rpu_config=rpu).to(dev)
        al.set_weights(lay.weight.detach().cpu(), lay.bias.detach().cpu()); al.eval()
        with torch.no_grad(): print(f"{bits:>4} | {mine:>15.3e} | {nmse(al(x)):>10.3e}")
    except Exception as e:
        print(f"{bits:>4} | {mine:>15.3e} | AIHWKit call failed: {e!r}")
