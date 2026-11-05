"""Plot the independent-error toy model, not an empirical learning success rate."""
from pathlib import Path
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


def main():
    if not os.environ.get("SLURM_JOB_ID"):
        raise RuntimeError("Run Python within a SLURM allocation.")
    output = Path(__file__).resolve().parents[1] / "research" / "figures"
    output.mkdir(parents=True, exist_ok=True)
    p = np.linspace(0, 1, 1001)
    probability = 3 * p**2 * (1 - p)
    peak_p, peak_probability = 2 / 3, 4 / 9
    assert probability[0] == probability[-1] == 0
    assert np.isclose(3 * peak_p**2 * (1 - peak_p), peak_probability)
    plt.rcParams.update({"font.size": 12, "axes.titlesize": 16,
                         "axes.labelsize": 12, "figure.facecolor": "white"})
    fig, ax = plt.subplots(figsize=(8.4, 5.4))
    ax.plot(p, probability, color="#2b7b80", linewidth=2.8)
    ax.scatter([peak_p, .85, .99],
               [peak_probability, 3 * .85**2 * .15, 3 * .99**2 * .01],
               color="#2b7b80", edgecolors="white", s=58, zorder=3)
    ax.annotate("Maximum: p = 2/3\nP = 4/9 = 44.44%",
                (peak_p, peak_probability), xytext=(.31, .37),
                arrowprops={"arrowstyle": "->", "color": "#536166"}, fontsize=11)
    ax.annotate("p = 0.99\nP = 2.94%", (.99, 3 * .99**2 * .01),
                xytext=(.72, .10),
                arrowprops={"arrowstyle": "->", "color": "#536166"}, fontsize=11)
    ax.set(title=r"Exactly two correct encodings: $3p^2(1-p)$",
           xlabel="Per-image correctness p",
           ylabel="Probability of exactly one error", xlim=(0, 1), ylim=(0, .5))
    ax.set_xticks(np.linspace(0, 1, 11))
    ax.set_yticks(np.linspace(0, .5, 6))
    ax.grid(color="#dfe4e5", linewidth=.65)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    fig.text(.5, .025,
             "Assumes independent errors with equal p. This is NOT the probability of a helpful update.",
             ha="center", fontsize=10, color="#4b575c")
    fig.tight_layout(rect=(0, .065, 1, 1))
    path = output / "triplet_single_error_probability.png"
    fig.savefig(path, dpi=200)
    plt.close(fig)
    for value in (.5, 2 / 3, .85, .9, .99):
        print(f"p={value:.6f}: exactly_one_error={3 * value**2 * (1 - value):.8f}")
    print(path)


if __name__ == "__main__":
    main()
