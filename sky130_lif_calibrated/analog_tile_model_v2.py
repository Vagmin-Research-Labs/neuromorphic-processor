"""
analog_tile_model_v2.py  --  ONE-FILE golden reference of the analog neuromorphic tile.

  binary spikes in -> weighted column current -> LIF neuron -> spikes out

Layers (each checkable against the one before):
  Level 1  lif_forward()        ideal floating-point golden model
  Level 2  quantize()           weight bit-width parameter, sweep 1..8 bits (PTQ and QAT)
  Level 3  NonIdeal/HwInstance  cell variation, current noise, neuron mismatch, leakage, IR drop
  Workload snn_train            256-64-10 spiking net, surrogate-gradient + quantisation-aware training
  Metrics  accuracy, spike rate/sparsity, energy per synaptic op, tile utilisation

PROVENANCE OF PARAMETERS (be explicit about this in the report)
  FROM YOUR SPICE (Xschem + ngspice, SKY130 Axon-Hillock, Vdd=1.2 V, Vref=0.7 V, Vleak=0 V):
      f-I points (0.2 nA to 20 nA), Q (charge per spike = 194.15 fC), i_leak (0 A),
      e_spike (42.27 fJ at 3 nA operating regime).
  STILL ASSUMED (replace when you simulate them):
      neuron_sigma (8.4%: from a corner run of reference models),
      w_sigma, noise, leak_sigma, r_ir  (SRAM cell and column not simulated yet).

Needs: numpy, scikit-learn, scipy, matplotlib.
"""
import argparse, json, math, os, sys
from dataclasses import dataclass
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

TILE = 128                       # crossbar is 128 x 128
DT = 10e-6                       # time step [s]. A weight of 1.0 means 'one input spike alone fires the
                                 # neuron', i.e. a current of Q/DT = ~19.4 nA for one time step.
RESET_MODE = "subtract"          # 'subtract': V -= Vth on a spike (keeps the overshoot; matches the
                                 # continuous-time circuit). 'zero': V = 0 (loses overshoot; coarse at DT=10us).

# Complete 10-point calibration from Xschem + ngspice (lif_neuron.sch, SKY130, Vdd=1.2 V, Vref=0.7 V, Vleak=0 V)
CAL = {
    "fi_tt_pA_Hz": [
        (200.0, 1121.403),       # 200 pA -> T = 891.74 us
        (500.0, 2726.717),       # 500 pA -> T = 366.74 us
        (1000.0, 5300.192),      # 1 nA   -> T = 188.67 us
        (2000.0, 10003.89),      # 2 nA   -> T = 99.96 us
        (3000.0, 15508.69),      # 3 nA   -> T = 64.48 us
        (5000.0, 27710.26),      # 5 nA   -> T = 36.09 us
        (8000.0, 40550.0),       # 8 nA   -> T = 24.66 us
        (12000.0, 59200.0),      # 12 nA  -> T = 16.89 us
        (15000.0, 72760.0),      # 15 nA  -> T = 13.74 us
        (20000.0, 94870.0),      # 20 nA  -> T = 10.54 us
    ],
    "Q": 1.9415e-13,             # charge per spike [C], mean of I_in / f over all 10 points (0.2-20 nA)
    "i_leak": 0.0,               # A, at Vleak = 0 V
    "e_spike": 4.227153e-14,     # J per spike measured at 3 nA (42.27 fJ, matching tile operating regime)
    "vdd": 1.2,
    "neuron_sigma_corners": 0.084,   # ASSUMED: run ss/ff/sf/fs corners to replace
}


def load_cal(path=None):
    return dict(CAL)


# ---------------------------------------------------------------- Level 1: ideal model
@dataclass
class LIFParams:
    vth: float = 1.0
    v_reset: float = 0.0
    leak: float = 0.0            # constant drain per step, normalised (= i_leak*DT/Q)
    t_ref: int = 0               # refractory steps (SPICE pulse width ~0.24 us << DT, so 0)


def params_from_spice(cal, dt=DT):
    return LIFParams(leak=cal["i_leak"] * dt / cal["Q"])


def lif_forward(W, spikes, p=LIFParams(), vth=None, gain=None, noise=0.0, r_ir=0.0, rng=None):
    """
    W      : (n_in, n_out)  normalised weights (1.0 = one spike fires the neuron)
    spikes : (B, T, n_in)   binary input spikes
    returns out spikes (B, T, n_out).
    Per step:  I = sum_i s_i*W_ij ;  V += I - leak (V >= 0) ;  fire if V >= Vth ;
               then reset (RESET_MODE) and hold for t_ref steps.
    Optional per-neuron vth / gain arrays, current noise and IR-drop are used by Level 3;
    with their defaults this IS the ideal golden model.
    """
    B, T, _ = spikes.shape
    n_out = W.shape[1]
    vth = np.full(n_out, p.vth) if vth is None else vth
    gain = np.ones(n_out) if gain is None else gain
    v = np.zeros((B, n_out))
    ref = np.zeros((B, n_out), dtype=int)
    out = np.zeros((B, T, n_out), dtype=np.float32)
    I_all = spikes @ W                                   # column current for every step
    for t in range(T):
        I = I_all[:, t, :]
        if r_ir:                                         # finite output resistance / IR drop
            I = I / (1.0 + r_ir * np.abs(I))
        if noise:
            I = I + noise * rng.standard_normal(I.shape)
        active = ref == 0
        v = np.where(active, np.maximum(v + gain * I - p.leak, 0.0), p.v_reset)
        fire = (v >= vth) & active
        out[:, t, :] = fire
        v = np.where(fire, v - vth, v) if RESET_MODE == "subtract" else np.where(fire, p.v_reset, v)
        ref[fire] = p.t_ref
        ref[~fire & (ref > 0)] -= 1
    return out


# ---------------------------------------------------------------- Level 2: quantisation
def quantize(W, bits):
    """Symmetric signed quantiser with MSE-optimal clipping.
    bits=None -> float. bits=1 -> sign(W)*mean|W|. bits>=2 -> 2^(bits-1)-1 levels per side."""
    if bits is None:
        return W
    if bits == 1:
        return np.sign(W) * np.mean(np.abs(W))
    lv = 2 ** (bits - 1) - 1
    mx = np.max(np.abs(W)) + 1e-12
    best_e, best_q = None, None
    for f in np.linspace(0.05, 1.0, 24):
        sc = mx * f
        q = np.round(np.clip(W, -sc, sc) / sc * lv) / lv * sc
        e = np.mean((W - q) ** 2)
        if best_e is None or e < best_e:
            best_e, best_q = e, q
    return best_q


# ---------------------------------------------------------------- Level 3: non-idealities
@dataclass
class NonIdeal:
    neuron_sigma: float = 0.084  # threshold/charge spread of the neuron  (ASSUMED, see header)
    w_sigma: float = 0.05        # cell-to-cell current variation, relative (ASSUMED)
    noise: float = 0.01          # rms current noise per step, normalised units (ASSUMED)
    leak_sigma: float = 0.5      # relative spread of neuron leakage (ASSUMED; leak is ~0 anyway)
    r_ir: float = 0.02           # IR drop / finite output resistance: I -> I/(1+r_ir*|I|) (ASSUMED)


@dataclass
class HwInstance:
    """One 'manufactured' chip: frozen random variations, drawn once."""
    Wp: np.ndarray
    vth: np.ndarray
    leak: float
    ni: NonIdeal

    @staticmethod
    def make(W, ni: NonIdeal, rng):
        Wp = W * (1 + ni.w_sigma * rng.standard_normal(W.shape))
        vth = 1.0 * (1 + ni.neuron_sigma * rng.standard_normal(W.shape[1]))
        return HwInstance(Wp, vth, ni.leak_sigma, ni)


def run_layer(W, spikes, p, hw: HwInstance = None, rng=None):
    if hw is None:
        return lif_forward(W, spikes, p)
    q = LIFParams(vth=1.0, leak=p.leak, t_ref=p.t_ref)
    return lif_forward(hw.Wp, spikes, q, vth=hw.vth, noise=hw.ni.noise, r_ir=hw.ni.r_ir, rng=rng)


def run_net(Ws, spikes, p, bits=None, ni: NonIdeal = None, rng=None, hw_list=None):
    """Level 1/2/3 in one call: bits=None, ni=None -> ideal; bits=3 -> quantised; ni -> non-ideal."""
    layer_spikes = []
    s = spikes
    for k, W in enumerate(Ws):
        Wq = quantize(W, bits)
        hw = None
        if ni is not None:
            hw = hw_list[k] if hw_list else HwInstance.make(Wq, ni, rng)
        leak_p = LIFParams(leak=p.leak * (1 + (ni.leak_sigma * rng.standard_normal() if ni else 0)),
                           t_ref=p.t_ref)
        s = run_layer(Wq, s, leak_p, hw, rng)
        layer_spikes.append(s)
    return layer_spikes


def predict(layer_spikes):
    return np.argmax(layer_spikes[-1].sum(axis=1), axis=1)


# ---------------------------------------------------------------- Metrics
def utilisation(shapes):
    """Cells used / cells in the tiles needed (rows and columns split into 128 chunks)."""
    tiles = sum(math.ceil(i / TILE) * math.ceil(o / TILE) for i, o in shapes)
    used = sum(i * o for i, o in shapes)
    return tiles, used / (tiles * TILE * TILE)


def energy_report(Ws, bits, x_spikes, layer_spikes, cal):
    """Energy per synaptic operation (SOP). MODELLED estimate, not measured:
    synapse event = Vdd*|w|*Q (current |w|Q/DT for DT), neuron = e_spike per output spike.
    Excludes SRAM cell, driver and converter overheads."""
    vdd, Q, e_sp = cal["vdd"], cal["Q"], cal["e_spike"]
    ins = [x_spikes] + layer_spikes[:-1]
    e_syn = sops = 0.0
    for W, s_in in zip(Ws, ins):
        Wq = np.abs(quantize(W, bits))
        events = s_in.sum(axis=(0, 1))                   # spikes per input line
        e_syn += float(np.sum(events[:, None] * Wq) * vdd * Q)
        sops += float(events.sum() * W.shape[1])
    n_spk = sum(float(s.sum()) for s in layer_spikes)
    e_tot = e_syn + n_spk * e_sp
    B = x_spikes.shape[0]
    return dict(E_per_SOP_fJ=e_tot / sops * 1e15, E_syn_share=e_syn / e_tot,
                E_per_inference_pJ=e_tot / B * 1e12)


def spike_stats(x_spikes, layer_spikes):
    r = [float(x_spikes.mean())] + [float(s.mean()) for s in layer_spikes]
    return dict(rate_in=r[0], rate_hidden=r[1], rate_out=r[2],
                sparsity_hidden=1 - r[1], sparsity_out=1 - r[2])


def operating_current_nA(rate_per_step, cal):
    """Typical input current of a neuron that fires 'rate_per_step' spikes per step: f*Q."""
    return rate_per_step / DT * cal["Q"] * 1e9


# ======================= WORKLOAD: SNN TRAINING =======================
T_STEPS = 25
P_MAX = 0.5                      # max spike probability per step (pixel = 1.0)


def _load_mnist(mnist_dir):
    """MNIST 28x28. Looks for the 4 idx .gz files in mnist_dir; otherwise downloads via
    scikit-learn fetch_openml (works out-of-the-box on Colab)."""
    import gzip

    def idx(name, img):
        with gzip.open(os.path.join(mnist_dir, name)) as f:
            d = np.frombuffer(f.read(), np.uint8)
        return d[16:].reshape(-1, 28, 28) if img else d[8:]

    try:
        Xa, ya = idx("train-images-idx3-ubyte.gz", 1), idx("train-labels-idx1-ubyte.gz", 0)
        Xb, yb = idx("t10k-images-idx3-ubyte.gz", 1), idx("t10k-labels-idx1-ubyte.gz", 0)
    except FileNotFoundError:
        from sklearn.datasets import fetch_openml
        print("Fetching MNIST via fetch_openml (cached after first download)...", flush=True)
        m = fetch_openml("mnist_784", version=1, as_frame=False)
        X = m.data.reshape(-1, 28, 28).astype(np.uint8)
        y = m.target.astype(int)
        Xa, ya, Xb, yb = X[:60000], y[:60000], X[60000:], y[60000:]
    return Xa, ya, Xb, yb


def _resize16(A):
    from scipy.ndimage import zoom
    return np.clip(zoom(A.astype(np.float32) / 255.0, (1, 16 / 28, 16 / 28), order=1), 0, 1).reshape(len(A), -1)


def load_data(seed=0, dataset="digits", ntrain=None, ntest=None, mnist_dir="mnist"):
    """Returns Xtr, ytr, Xte, yte with 256 inputs in [0,1]. dataset = 'digits' or 'mnist'."""
    if dataset == "mnist":
        Xtr, ytr, Xte, yte = _load_mnist(mnist_dir)
        rng = np.random.default_rng(seed)
        i = rng.permutation(len(Xtr))[: ntrain or len(Xtr)]
        j = rng.permutation(len(Xte))[: ntest or len(Xte)]
        return _resize16(Xtr[i]), ytr[i], _resize16(Xte[j]), yte[j]
    from sklearn.datasets import load_digits
    d = load_digits()
    X = (d.images / 16.0).repeat(2, axis=1).repeat(2, axis=2).reshape(len(d.images), -1)  # 256
    y = d.target
    idx = np.random.default_rng(seed).permutation(len(X))
    n_tr = int(0.8 * len(X))
    return X[idx[:n_tr]], y[idx[:n_tr]], X[idx[n_tr:]], y[idx[n_tr:]]


def encode(X, rng, T=T_STEPS):
    """Rate coding: each step a Bernoulli spike with probability pixel*P_MAX -> (B, T, n_in)."""
    return (rng.random((X.shape[0], T, X.shape[1])) < X[:, None, :] * P_MAX).astype(np.float32)


def lif_fwd(I, leak=0.0):
    """Training-time neuron: SAME rule as lif_forward (selfcheck proves they agree)."""
    B, T, n = I.shape
    V = np.zeros((B, n), np.float32)
    S = np.zeros_like(I)
    U = np.zeros_like(I)
    for t in range(T):
        u = V + I[:, t] - leak
        v = np.maximum(u, 0.0)
        s = (v >= 1.0).astype(np.float32)
        U[:, t] = u
        S[:, t] = s
        V = v - s if RESET_MODE == "subtract" else v * (1 - s)
    return S, U


def lif_bwd(gS, S, U):
    """Backprop through time. Surrogate d spike/d v = max(0, 1-|v-1|). Reset path detached."""
    B, T, n = gS.shape
    gI = np.zeros_like(gS)
    gV = np.zeros((B, n), np.float32)
    for t in reversed(range(T)):
        v = np.maximum(U[:, t], 0.0)
        carry = 1.0 if RESET_MODE == "subtract" else (1 - S[:, t])
        g_v = gS[:, t] * np.maximum(0.0, 1 - np.abs(v - 1)) + gV * carry
        g_u = g_v * (U[:, t] > 0)
        gI[:, t] = g_u
        gV = g_u
    return gI


def forward(W1, W2, x, bits, leak):
    Q1, Q2 = quantize(W1, bits), quantize(W2, bits)        # QAT: quantised weights in forward
    S1, U1 = lif_fwd(x @ Q1, leak)
    S2, U2 = lif_fwd(S1 @ Q2, leak)
    return Q1, Q2, S1, U1, S2, U2


def evaluate(W1, W2, X, y, bits=None, leak=0.0, seed=1):
    x = encode(X, np.random.default_rng(seed))
    S2 = forward(W1, W2, x, bits, leak)[4]
    return float(np.mean(np.argmax(S2.sum(1), 1) == y))


def train(Xtr, ytr, bits=None, epochs=60, lr=0.006, leak=0.0, W1=None, W2=None, seed=0,
          batch=64, scale=0.5, verbose=False):
    rng = np.random.default_rng(seed)
    W1 = rng.normal(0.0, 0.03, (256, 64)).astype(np.float32) if W1 is None else W1.copy()
    W2 = rng.normal(0.05, 0.4, (64, 10)).astype(np.float32) if W2 is None else W2.copy()
    m = [np.zeros_like(W1), np.zeros_like(W2)]
    v = [np.zeros_like(W1), np.zeros_like(W2)]
    k = 0
    for ep in range(epochs):
        order = rng.permutation(len(Xtr))
        tot = 0.0
        for b in range(0, len(order), batch):
            ii = order[b: b + batch]
            x = encode(Xtr[ii], rng)
            y = ytr[ii]
            Q1, Q2, S1, U1, S2, U2 = forward(W1, W2, x, bits, leak)
            z = S2.sum(1) * scale
            z -= z.max(1, keepdims=True)
            p = np.exp(z)
            p /= p.sum(1, keepdims=True)
            tot += -np.log(p[np.arange(len(y)), y] + 1e-9).sum()
            g = p.copy()
            g[np.arange(len(y)), y] -= 1
            g *= scale / len(y)
            gI2 = lif_bwd(np.repeat(g[:, None, :], S2.shape[1], 1).astype(np.float32), S2, U2)
            dW2 = np.einsum("bti,btk->ik", S1, gI2)
            gI1 = lif_bwd(gI2 @ Q2.T, S1, U1)
            dW1 = np.einsum("bti,btj->ij", x, gI1)
            k += 1                                          # Adam; STE: grad w.r.t. Q applied to W
            for j, (W, dW) in enumerate(((W1, dW1), (W2, dW2))):
                m[j] = 0.9 * m[j] + 0.1 * dW
                v[j] = 0.999 * v[j] + 0.001 * dW ** 2
                W -= lr * (m[j] / (1 - 0.9 ** k)) / (np.sqrt(v[j] / (1 - 0.999 ** k)) + 1e-8)
        if verbose:
            print(f"  epoch {ep+1:2d} loss {tot/len(Xtr):.3f}")
    return W1, W2


# ======================= EXPERIMENTS =======================
tm = sys.modules[__name__]
OUT = os.path.dirname(os.path.abspath(__file__))
cal = tm.load_cal()
P = tm.params_from_spice(cal)
Xtr = ytr = Xte = yte = None
EPOCHS, QAT_EPOCHS, N_SEEDS, LR = 60, 15, 3, 0.006
DATASET_LABEL = ""
PREFIX = ""
EVAL_SEEDS = (1, 2, 3)


def acc_golden(Ws, bits=None, ni=None, seeds=EVAL_SEEDS, hw_seed=0):
    """Accuracy of the Level-1/2/3 tile model on the test set (averaged over input-spike draws)."""
    a = []
    for sd in seeds:
        x = encode(Xte, np.random.default_rng(sd))
        ls = tm.run_net(Ws, x, P, bits, ni, np.random.default_rng(hw_seed + sd))
        a.append(np.mean(tm.predict(ls) == yte))
    return float(np.mean(a))


def trained(seed=0, bits=None, epochs=None, init=None, lr=None):
    epochs = epochs or EPOCHS
    lr = lr or LR
    kw = {} if init is None else dict(W1=init[0], W2=init[1])
    return train(Xtr, ytr, bits=bits, epochs=epochs, lr=lr, leak=P.leak, seed=seed, **kw)


def save(name, fig):
    fig.tight_layout()
    fig.savefig(os.path.join(OUT, name), dpi=160)
    plt.close(fig)


# ------------------------------------------------------------------ selfcheck
def stage_selfcheck():
    W = trained(0)
    x = encode(Xte, np.random.default_rng(1))
    ls = tm.run_net(list(W), x, P)
    a_g = np.mean(tm.predict(ls) == yte)
    a_t = evaluate(*W, Xte, yte, None, P.leak, seed=1)
    print(f"reset mode: {RESET_MODE}")
    print(f"Level-1 golden accuracy {a_g:.4f}  |  training-forward accuracy {a_t:.4f}  "
          f"|  identical: {abs(a_g - a_t) < 1e-9}")
    a8 = acc_golden(list(W), bits=8)
    af = acc_golden(list(W))
    print(f"Level-2 check: 8-bit {a8:.4f} vs float {af:.4f}")
    ni0 = tm.NonIdeal(0, 0, 0, 0, 0)
    print(f"Level-3 check: all non-idealities = 0 -> {acc_golden(list(W), None, ni0):.4f} (must equal float)")


# ------------------------------------------------------------------ sweep
def stage_sweep(seeds=None):
    seeds = seeds or tuple(range(N_SEEDS))
    bits = list(range(1, 9))
    ptq = np.zeros((len(seeds), 8))
    qat = np.zeros_like(ptq)
    fl = []
    for si, sd in enumerate(seeds):
        W = trained(sd)
        fl.append(acc_golden(list(W)))
        for bi, b in enumerate(bits):
            ptq[si, bi] = acc_golden(list(W), b)
            Wq = trained(sd, bits=b, epochs=QAT_EPOCHS, init=W, lr=LR * 0.67)
            qat[si, bi] = acc_golden(list(Wq), b)
            print(f"  seed {sd} bits {b}: PTQ {ptq[si, bi]:.3f}  QAT {qat[si, bi]:.3f}", flush=True)
            if si == 0:
                np.savez(os.path.join(OUT, f"weights_{b}bit.npz"), W1=Wq[0], W2=Wq[1])
        print(f"seed {sd}: float {fl[-1]:.3f}  QAT {np.round(qat[si], 3)}", flush=True)
    f = float(np.mean(fl))
    m = qat.mean(0)
    best = next((b for b, a in zip(bits, m) if a >= f - 0.01), None)
    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    ax.axhline(f, color="k", ls="--", label=f"float ({f:.3f})")
    ax.axhspan(f - 0.01, f, color="g", alpha=0.12, label="within 1%")
    ax.errorbar(bits, ptq.mean(0), ptq.std(0), marker="o", label="post-training quantisation")
    ax.errorbar(bits, m, qat.std(0), marker="s", label="quantisation-aware training")
    ax.set_xlabel("weight bit-width")
    ax.set_ylabel("test accuracy")
    ax.legend()
    ax.grid(alpha=0.3)
    ax.set_title(f"Accuracy vs weight bits (smallest within 1%: {best} bit)
{DATASET_LABEL}", fontsize=10)
    save(f"{PREFIX}acc_vs_bits.png", fig)
    json.dump(dict(bits=bits, float_acc=f, ptq=ptq.mean(0).tolist(), qat=m.tolist(), chosen_bits=best,
                   reset_mode=RESET_MODE),
              open(os.path.join(OUT, "sweep_result.json"), "w"), indent=1)
    print("float", round(f, 4), "| PTQ", np.round(ptq.mean(0), 3), "| QAT", np.round(m, 3), "| chosen bits:", best)


# ------------------------------------------------------------------ nonideal + metrics
def stage_nonideal():
    sw = json.load(open(os.path.join(OUT, "sweep_result.json")))
    b = sw["chosen_bits"]
    d = np.load(os.path.join(OUT, f"weights_{b}bit.npz"))
    Ws = [d["W1"], d["W2"]]
    NI = tm.NonIdeal
    SEED = (1,)                                           # SAME input draws for every number below
    base = acc_golden(Ws, b, seeds=SEED)
    full = [acc_golden(Ws, b, NI(), seeds=SEED, hw_seed=100 + k) for k in range(15)]
    print(f"{b}-bit ideal {base:.3f} | all non-idealities {np.mean(full):.3f} +- {np.std(full):.3f} (15 chips)")
    off = dict(neuron_sigma=0, w_sigma=0, noise=0, leak_sigma=0, r_ir=0)
    abl = {}
    for k, v in dict(neuron_sigma=0.084, w_sigma=0.05, noise=0.01, r_ir=0.02).items():
        o = dict(off)
        o[k] = v
        abl[k] = float(np.mean([acc_golden(Ws, b, NI(**o), seeds=SEED, hw_seed=200 + j) for j in range(8)]))
        print(f"  only {k:13s}= {v}: {abl[k]:.3f}")
    grid = [0, 0.05, 0.1, 0.2, 0.3, 0.4]
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.5))
    for k, lab in (("w_sigma", "cell variation"), ("neuron_sigma", "neuron threshold")):
        ys = [np.mean([acc_golden(Ws, b, NI(**{**off, k: s}), seeds=SEED, hw_seed=300 + j) for j in range(6)])
              for s in grid]
        ax[0].plot(grid, ys, marker="o", label=lab)
        print(f"  sweep {lab:17s}:", " ".join(f"{s:.2f}->{y:.3f}" for s, y in zip(grid, ys)))
    ax[0].set_xlabel("relative sigma")
    ax[0].set_ylabel("accuracy")
    ax[0].legend()
    ax[0].grid(alpha=0.3)
    ax[0].set_title(f"One non-ideality at a time ({b}-bit weights)
{DATASET_LABEL}", fontsize=9)
    ax[1].bar(["ideal", "all non-ideal"], [base, np.mean(full)], yerr=[0, np.std(full)])
    ax[1].set_ylim(0.85, 1.0)
    for k_, v_ in enumerate([base, np.mean(full)]):
        ax[1].text(k_, v_ + 0.008, f"{v_:.3f}", ha="center")
    ax[1].set_ylabel("accuracy (axis starts at 0.85)")
    ax[1].set_title(f"{b}-bit weights, all non-idealities on (15 chips)", fontsize=9)
    save(f"{PREFIX}nonideal.png", fig)
    x = encode(Xte, np.random.default_rng(1))
    ls = tm.run_net(Ws, x, P, b)
    st = tm.spike_stats(x, ls)
    en = tm.energy_report(Ws, b, x, ls, cal)
    tiles, util = tm.utilisation([(256, 64), (64, 10)])
    print("spike stats:", {k: round(v, 3) for k, v in st.items()})
    print(f"energy: {en['E_per_SOP_fJ']:.3f} fJ/SOP, {en['E_per_inference_pJ']:.1f} pJ/inference, "
          f"synapse share {en['E_syn_share']:.0%} | tiles {tiles}, utilisation {util:.1%}")
    i_h = operating_current_nA(st["rate_hidden"], cal)
    i_o = operating_current_nA(st["rate_out"], cal)
    lo = min(p[0] for p in cal["fi_tt_pA_Hz"]) / 1000.0
    hi = max(p[0] for p in cal["fi_tt_pA_Hz"]) / 1000.0
    print(f"typical neuron input current: hidden ~{i_h:.2f} nA, output ~{i_o:.2f} nA "
          f"(SPICE calibration covers {lo:.2f}-{hi:.2f} nA)")
    if min(i_h, i_o) < lo:
        print("  WARNING: the tile operates BELOW your lowest SPICE point. Add f-I points there (CAL list).")
    else:
        print("  CALIBRATION CHECK PASSED: both hidden and output operating currents lie inside SPICE range.")
    json.dump(dict(bits=b, reset_mode=RESET_MODE, ideal=base, nonideal_mean=float(np.mean(full)),
                   nonideal_std=float(np.std(full)), ablation=abl, spikes=st, energy=en, tiles=tiles,
                   utilisation=util, op_current_nA=dict(hidden=i_h, output=i_o)),
              open(os.path.join(OUT, "nonideal_result.json"), "w"), indent=1)


# ------------------------------------------------------------------ ficurve (software LIF vs SPICE)
def soft_rate(I, dt, Q, mode, i_leak=0.0, n_steps=6000):
    """Firing rate of ONE software neuron driven by a constant current I [A]: simulated with the
    exact update rule (V += (I-i_leak)*dt/Q ; fire at V>=1 ; reset by 'zero' or 'subtract')."""
    dv = (I - i_leak) * dt / Q
    if dv <= 0:
        return 0.0
    v, n = 0.0, 0
    for _ in range(n_steps):
        v += dv
        if v >= 1.0:
            n += 1
            v = v - 1.0 if mode == "subtract" else 0.0
    return n / (n_steps * dt)


def stage_ficurve():
    Q, il = cal["Q"], cal["i_leak"]
    pts = np.array(sorted(cal["fi_tt_pA_Hz"]), float)
    Is = np.logspace(np.log10(0.5 * pts[0, 0]), np.log10(1.3 * pts[-1, 0]), 120) * 1e-12
    cases = (("zero", DT, "tab:red"), ("subtract", DT, "tab:orange"), ("zero", DT / 10, "tab:blue"))
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for mode, dt, c in cases:
        ax[0].loglog(Is * 1e12, [max(soft_rate(i, dt, Q, mode), 1e-3) for i in Is], c, lw=1.2,
                     label=f"software LIF, dt={dt*1e6:g} us, reset={mode}")
    ax[0].loglog(pts[:, 0], pts[:, 1], "ko", ms=6, label="SPICE (SKY130 Axon-Hillock)")
    ax[0].set_xlabel("input current (pA)")
    ax[0].set_ylabel("firing rate (Hz)")
    ax[0].legend(fontsize=7)
    ax[0].grid(alpha=0.3, which="both")
    ax[0].set_title("f-I curve: software golden model vs SPICE (0.2-20 nA)", fontsize=9)
    print(f"{'Iin(pA)':>8} {'SPICE Hz':>9} | " + " | ".join(f"{m[:4]} dt={d*1e6:g}us  err%" for m, d, _ in cases))
    errs = {k: [] for k in range(len(cases))}
    for i, f in pts:
        row = []
        for k, (mode, dt, _) in enumerate(cases):
            a = soft_rate(i * 1e-12, dt, Q, mode)
            errs[k].append(100 * (a - f) / f)
            row.append(f"{a:9.0f} {errs[k][-1]:6.1f}")
        print(f"{i:8.0f} {f:9.0f} | " + " | ".join(row))
    for k, (mode, dt, c) in enumerate(cases):
        ax[1].semilogx(pts[:, 0], errs[k], "o-", color=c, label=f"dt={dt*1e6:g} us, {mode}")
    ax[1].axhline(0, color="k", lw=0.5)
    ax[1].set_xlabel("input current (pA)")
    ax[1].set_ylabel("software - SPICE (%)")
    ax[1].legend(fontsize=7)
    ax[1].grid(alpha=0.3)
    ax[1].set_title("Error vs SPICE", fontsize=9)
    save("fi_spice_vs_software.png", fig)
    qi = pts[:, 0] * 1e-12 / pts[:, 1]
    print(f"charge per spike from SPICE points: {qi.min()*1e15:.1f} to {qi.max()*1e15:.1f} fC; model Q = {Q*1e15:.1f} fC")
    for k, (mode, dt, _) in enumerate(cases):
        print(f"max |error| dt={dt*1e6:g}us reset={mode}: {np.max(np.abs(errs[k])):.1f}%")


# ------------------------------------------------------------------ bit-slicing
def slice_weights(W, sigma, rng):
    """Two 4-bit cells per weight: q = 16*h + l, h,l in [-7,7] (about 8-bit, +-119 levels).
    Each cell has its own independent relative current error ~ N(0, sigma)."""
    sc = np.max(np.abs(W))
    q = np.round(W / sc * 119)
    h = np.clip(np.round(q / 16), -7, 7)
    l = np.clip(q - 16 * h, -7, 7)
    e1, e2 = (1 + sigma * rng.standard_normal(W.shape) for _ in range(2))
    return sc / 119 * (16 * h * e1 + l * e2)


def stage_slice():
    b4 = np.load(os.path.join(OUT, "weights_4bit.npz"))
    b8 = np.load(os.path.join(OUT, "weights_8bit.npz"))
    W4, W8 = [b4["W1"], b4["W2"]], [b8["W1"], b8["W2"]]
    x = encode(Xte, np.random.default_rng(1))
    acc = lambda Ws: float(np.mean(tm.predict(tm.run_net(Ws, x, P)) == yte))
    ref8 = acc([quantize(w, 8) for w in W8])
    sig = [0, 0.05, 0.10, 0.20, 0.30]
    res = {k: [] for k in ("1 cell, 4-bit", "2 cells sliced (~8-bit)")}
    print(f"digital 8-bit reference (no cell error): {ref8:.4f}")
    for s_ in sig:
        r1, r2 = [], []
        for k in range(8):
            rng = np.random.default_rng(900 + k)
            r1.append(acc([quantize(w, 4) * (1 + s_ * rng.standard_normal(w.shape)) for w in W4]))
            r2.append(acc([slice_weights(w, s_, rng) for w in W8]))
        res["1 cell, 4-bit"].append((np.mean(r1), np.std(r1)))
        res["2 cells sliced (~8-bit)"].append((np.mean(r2), np.std(r2)))
        print(f"cell sigma {s_:4.2f}:  1x4-bit {np.mean(r1):.4f}+-{np.std(r1):.4f}   "
              f"sliced 2x4-bit {np.mean(r2):.4f}+-{np.std(r2):.4f}")
    fig, ax = plt.subplots(figsize=(6, 3.8))
    for k, v in res.items():
        ax.errorbar(sig, [m for m, _ in v], [d for _, d in v], marker="o",
                    label=k + (" (1x area)" if "1 cell" in k else " (2x area)"))
    ax.axhline(ref8, color="k", ls="--", lw=0.8, label="digital 8-bit")
    ax.set_xlabel("cell-to-cell current sigma (relative)")
    ax.set_ylabel("test accuracy")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    ax.set_title(f"Bit-slicing vs single 4-bit cell
{DATASET_LABEL}", fontsize=10)
    save(f"{PREFIX}bit_slicing.png", fig)


# ------------------------------------------------------------------ export (co-simulation vectors)
def stage_export():
    """Pick ONE hidden neuron and ONE test image, write its column current as a SPICE PWL source and
    the spike steps the Python model predicts. Run the PWL through your xschem neuron and compare."""
    sw = json.load(open(os.path.join(OUT, "sweep_result.json")))
    b = sw["chosen_bits"]
    W1 = quantize(np.load(os.path.join(OUT, f"weights_{b}bit.npz"))["W1"], b)
    x = encode(Xte[:60], np.random.default_rng(5))
    I_norm_all = x @ W1                                           # (img, step, neuron)
    pos = np.maximum(I_norm_all, 0)                               # the circuit cannot sink below 0 V here
    neg_share = (I_norm_all < 0).mean(axis=1)                     # share of steps with negative current
    cand = [(n, j) for n in range(60) for j in range(W1.shape[1]) if neg_share[n, j] == 0]
    if not cand:
        print("no purely positive column current found; try more images")
        return
    out_all = lif_forward(W1, x, P)                               # golden model, full layer
    n, j = min(cand, key=lambda nj: abs(out_all[nj[0], :, nj[1]].sum() - 6))
    I_amp = pos[n, :, j] * cal["Q"] / DT                          # normalised -> amps
    pairs = []
    for k, I in enumerate(I_amp):
        pairs += [(k * DT, I), ((k + 1) * DT - 10e-9, I)]
    pairs.append((len(I_amp) * DT, 0.0))
    pwl = "PWL(" + " ".join(f"{t:.9g} {i:.6g}" for t, i in pairs) + ")"
    steps = np.nonzero(out_all[n, :, j])[0]
    exp = dict(image=int(n), neuron=int(j), dt_s=DT, t_stop_s=len(I_amp) * DT, reset_mode=RESET_MODE,
               spike_steps=[int(s) for s in steps], spike_time_end_of_step_s=[float((s + 1) * DT) for s in steps],
               max_current_nA=float(I_amp.max() * 1e9), mean_current_nA=float(I_amp.mean() * 1e9),
               note="SPICE spikes should land within about +-1 step; first spike may come earlier because "
                    "Vmem starts at 0 V while later spikes start from the reset undershoot.")
    open(os.path.join(OUT, "cosim_pwl.txt"), "w").write(pwl + "
")
    json.dump(exp, open(os.path.join(OUT, "cosim_expected.json"), "w"), indent=1)
    print(f"image {n}, hidden neuron {j}: Python predicts {len(steps)} spikes at steps {list(map(int, steps))}")
    print(f"column current: mean {exp['mean_current_nA']:.2f} nA, max {exp['max_current_nA']:.2f} nA")
    print(f"Wrote cosim_pwl.txt (paste as the value of I_in) and cosim_expected.json.")
    print(f"In ngspice use:  .tran 0.2u {len(I_amp) * DT * 1e6:.0f}u   then compare spike times with cosim_expected.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--stage", required=True)
    ap.add_argument("--dataset", default="digits", choices=["digits", "mnist"])
    ap.add_argument("--ntrain", type=int)
    ap.add_argument("--ntest", type=int)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--qat-epochs", type=int, default=15)
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--mnist-dir", default="mnist")
    ap.add_argument("--reset", default="subtract", choices=["subtract", "zero"])
    a = ap.parse_args()
    EPOCHS, QAT_EPOCHS, N_SEEDS, RESET_MODE = a.epochs, a.qat_epochs, a.seeds, a.reset
    PREFIX = "mnist_" if a.dataset == "mnist" else ""
    Xtr, ytr, Xte, yte = load_data(0, a.dataset, a.ntrain, a.ntest, a.mnist_dir)
    DATASET_LABEL = (f"{'MNIST (16x16)' if a.dataset == 'mnist' else 'digits (8x8 upsampled to 16x16)'}, "
                     f"{len(Xtr)} train / {len(Xte)} test")
    print(f"dataset {a.dataset}: {len(Xtr)} train / {len(Xte)} test, {Xtr.shape[1]} inputs | reset={RESET_MODE}")
    stages = {"selfcheck": stage_selfcheck, "sweep": stage_sweep, "nonideal": stage_nonideal,
              "ficurve": stage_ficurve, "slice": stage_slice, "export": stage_export}
    for s_ in (["selfcheck", "sweep", "nonideal", "ficurve", "slice", "export"] if a.stage == "all" else [a.stage]):
        print(f"
=== stage: {s_} ===", flush=True)
        stages[s_]()
