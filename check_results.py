"""Check every number of the README from the saved results and draw the figures."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

E_MAC, E_AC = 4.6, 0.9  # picojoule per 32-bit multiply-add and per 32-bit addition (Horowitz 2014, 45 nm)
BLUE, ORANGE, INK, GREY = "#257de0", "#f47230", "#191919", "#666666"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": GREY, "xtick.color": GREY,
                     "ytick.color": GREY, "axes.edgecolor": "#cccccc", "axes.spines.top": False,
                     "axes.spines.right": False, "figure.dpi": 200, "savefig.bbox": "tight"})

data = json.load(open("results/runs.json", encoding="utf-8"))
saved = np.load("results/predictions_seed42.npz")
snr, label = saved["snr"], saved["label"]
types = data["signal_types"]


def runs(model, timesteps=None):
    return [r for r in data["runs"] if r["model"] == model and r["timesteps"] == timesteps]


def clear(run):
    """Mean accuracy over the clear signals (signal-to-noise ratio of 10 dB or more)."""
    return np.mean([a for level, a in run["accuracy_by_snr"].items() if int(level) >= 10])


def show(name, values):
    print(f"  {name}: {np.mean(values):.2f} ± {np.std(values, ddof=1):.2f}")


# 1. Do the saved predictions of seed 42 give the reported accuracies?
print("1. Recalculated from the saved predictions (seed 42)")
for name, run in (("cnn", runs("cnn")[0]), ("snn_t2", runs("snn", 2)[0]), ("snn_t4", runs("snn", 4)[0]),
                  ("snn_t6", runs("snn", 6)[0])):
    right = saved[name] == label
    assert abs(right.mean() * 100 - run["accuracy"]) < 0.001
    for level, accuracy in run["accuracy_by_snr"].items():
        assert abs(right[snr == int(level)].mean() * 100 - accuracy) < 0.001
    print(f"  {name}: {right.mean() * 100:.2f}% on {len(label)} signals, clear signals {clear(run):.2f}%. OK")

# 2. Main comparison over three seeds
cnn, snn = runs("cnn"), runs("snn", 4)
print("2. Three runs (mean ± standard deviation)")
show("CNN accuracy", [r["accuracy"] for r in cnn])
show("SNN accuracy", [r["accuracy"] for r in snn])
show("CNN, clear signals", [clear(r) for r in cnn])
show("SNN, clear signals", [clear(r) for r in snn])

# 3. Energy. Three layer groups get values that are not spikes: the first convolution, the attention
#    layers and the first dense layer. They need real multiplications in every timestep.
macs = data["macs_per_signal"]
no_spikes = 2 * 64 * 7 * 1024 + 2 * (64 * 8 * 2 + 128 * 16 * 2) + 256 * 32 * 2 + 1024 * 256
print("3. Energy estimate in microjoule per signal")
print(f"  CNN: {macs * E_MAC / 1e6:.0f}")
for steps in (2, 4, 6):
    rate = np.mean([r["firing_rate"] for r in runs("snn", steps)])
    simple = macs * steps * rate * E_AC / 1e6
    careful = ((macs - no_spikes) * steps * rate * E_AC + no_spikes * steps * E_MAC) / 1e6
    print(f"  SNN T={steps}: firing rate {rate:.1%}, simple {simple:.0f} ({macs * E_MAC / 1e6 / simple:.1f}x less), "
          f"careful {careful:.0f} ({macs * E_MAC / 1e6 / careful:.1f}x less)")
print("  Time per signal on a GPU in microseconds:",
      {k: round(v / 128 * 1000) for k, v in data["gpu_ms_per_128_signals"].items()})

# 4. Which signal types does the SNN lose?
def by_type(group):
    return np.mean([[r["accuracy_by_type_clear_signals"][t] for t in types] for r in group], axis=0)

a, b = by_type(cnn), by_type(snn)
order = np.argsort(b - a)
print("4. Clear signals: types with the largest loss")
for i in order[:6]:
    print(f"  {types[i]}: CNN {a[i]:.1f}%, SNN {b[i]:.1f}%")
print(f"  Types that lose less than 2 points: {int((a - b < 2).sum())} of {len(types)}")

# Figure 1: accuracy at every noise level
levels = [int(v) for v in cnn[0]["accuracy_by_snr"]]
fig, ax = plt.subplots(figsize=(7, 3.8))
for group, color, name in ((cnn, BLUE, "CNN"), (snn, ORANGE, "SNN, T=4")):
    lines = np.array([list(r["accuracy_by_snr"].values()) for r in group])
    ax.fill_between(levels, lines.min(0), lines.max(0), color=color, alpha=0.18, linewidth=0)
    ax.plot(levels, lines.mean(0), color=color, linewidth=2)
    ax.annotate(name, (levels[-1], lines.mean(0)[-1]), xytext=(6, 0), textcoords="offset points", va="center")
ax.set(xlabel="Signal-to-noise ratio in dB (right = clearer signal)", ylabel="Accuracy in %", ylim=(0, 100))
ax.grid(axis="y", color="#eeeeee")
ax.set_title("With clear signals, the CNN stays about 8 points ahead", loc="left", fontsize=11)
fig.savefig("figures/accuracy_by_noise.png")

# Figure 2: loss per signal type
top = order[:10][::-1]
fig, ax = plt.subplots(figsize=(7, 4))
ax.hlines(range(len(top)), b[top], a[top], color="#cccccc", linewidth=2, zorder=1)
ax.scatter(a[top], range(len(top)), color=BLUE, s=60, label="CNN", zorder=2)
ax.scatter(b[top], range(len(top)), color=ORANGE, s=60, label="SNN, T=4", zorder=2)
ax.set_yticks(range(len(top)), [types[i] for i in top])
ax.set(xlabel="Accuracy in % (clear signals, mean of three runs)", xlim=(0, 104))
ax.grid(axis="x", color="#eeeeee")
ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower left")
ax.set_title("The SNN loses most on AM-SSB-WC and dense QAM signals", loc="left", fontsize=11)
fig.savefig("figures/loss_by_signal_type.png")
print("Figures saved")
