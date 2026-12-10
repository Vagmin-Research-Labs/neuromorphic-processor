# SKY130-Calibrated 128×128 Analog Neuromorphic Tile Model

Golden reference Python model (`analog_tile_model_v2.py`) calibrated against transistor-level Xschem + ngspice simulations of the Mead Axon-Hillock LIF neuron in SKY130 (`Vdd = 1.2 V`, `Vref = 0.7 V`, `Vleak = 0 V`).

## Calibrated Circuit Parameters (10-Point f–I Sweep, 0.2–20 nA)
- **Charge per spike ($Q$):** `194.15 fC` (mean across 0.2–20 nA)
- **Energy per spike ($E_{\text{spike}}$):** `42.27 fJ` (measured at 3 nA operating regime)
- **Static leakage ($I_{\text{leak}}$):** `~0 A` at `Vleak = 0 V`
- **Time step ($\Delta t$):** `10 µs` with `subtract` reset rule

## Key Results (256-64-10 MNIST SNN, 25 Steps, 3 Crossbar Tiles)
- **4-bit QAT Accuracy:** `94.53%` ideal (`93.73%` float) and `94.13% ± 0.31%` across 15 simulated chips (`neuron_sigma = 8.4%`, `w_sigma = 5%`, `noise = 1%`, `r_ir = 2%`)
- **Operating Currents:** `1.79 nA` (hidden) and `2.97 nA` (output), aligned with the 3 nA SPICE operating point
- **Sparsity & Energy:** `90.79%` hidden sparsity, `84.69%` output sparsity, `35.38 fJ/SOP`, `956.07 pJ` per inference

## Files
- `analog_tile_model_v2.py` — Ideal (Level 1), quantized (Level 2), and non-ideal (Level 3) crossbar simulator + surrogate-gradient QAT training
- `cosim_pwl.txt` & `cosim_expected.json` — 250 µs PWL current trace (MNIST test image 47, hidden neuron 50) and expected spike steps for closed-loop ngspice co-simulation
- `sweep_result.json` & `nonideal_result.json` — Saved quantization sweep and 15-chip non-ideality ablation metrics
- `*.png` — Software vs. SPICE f–I comparison, QAT bit-width sweep, bit-slicing, and non-ideality plots

## Quick Run
```bash
pip install numpy scikit-learn scipy matplotlib
python analog_tile_model_v2.py --stage all --dataset mnist --ntrain 6000 --ntest 1500
