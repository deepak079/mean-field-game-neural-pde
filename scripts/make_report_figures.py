"""Make the figures of the report (report/figures/) from the code and configs/base.yaml.

    python scripts/make_report_figures.py            # all figures
    python scripts/make_report_figures.py phi_map    # one of them

phi_map  The map Phi(mbar) from the finite-difference solvers: (a) over a wide range of beliefs,
         with the diagonal; (b) near the equilibrium, with the three evaluations of the PINN
         equilibrium search (numbers of the run reported in Section 4 of the report).
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from mfg.benchmarks import merton_pi, population_mean, population_var
from mfg.fd.equilibrium import phi, solve_equilibrium
from mfg.params import Params

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "report" / "figures"

# The style of the figures in DS's notes (docs/notes/figures): one palette for the whole report.
INK, INK_2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
FD = "#1e468c"  # finite differences, the benchmark
PINN = "#eb6834"  # the networks
REF = "#8f8e88"  # references: no penalty, Merton, the diagonal

plt.rcParams.update(
    {
        "font.size": 10,
        "axes.edgecolor": GRID,
        "axes.labelcolor": INK_2,
        "xtick.color": INK_2,
        "ytick.color": INK_2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.8,
        "axes.axisbelow": True,
        "legend.frameon": False,
        "savefig.bbox": "tight",
    }
)


def title(ax, text):
    ax.set_title(text, loc="left", color=INK, fontsize=11)


def note(ax, text, xy, xytext, color=INK, ha="left"):
    """An annotation with a thin leader line, as in the notes."""
    ax.annotate(
        text,
        xy=xy,
        xytext=xytext,
        textcoords="data",
        fontsize=9,
        color=color,
        ha=ha,
        arrowprops=dict(arrowstyle="-", color=INK_2, lw=0.8, shrinkA=2, shrinkB=3),
    )


# The PINN equilibrium run of the report (Section 4): belief -> Phi from the networks.
PINN_RUN = [(1.110201, 1.062086), (1.062086, 1.065167), (1.064982, 1.064971)]


def phi_map(p: Params):
    wide = np.linspace(0.0, 2.2, 23)
    near = np.linspace(1.04, 1.12, 33)
    phi_wide = np.array([phi(p, m) for m in wide])
    phi_near = np.array([phi(p, m) for m in near])
    mbar_fd = solve_equilibrium(p).mbar

    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.1))
    a.plot(wide, wide, color=REF, lw=1.4, ls="--")
    a.plot(wide, phi_wide, color=FD, lw=2.2)
    a.plot([mbar_fd], [mbar_fd], "o", ms=6, color=FD)
    note(a, "average created = believed", (1.75, 1.75), (0.15, 1.95), color=INK_2)
    note(a, r"$\Phi(\bar m)$: nearly flat", (1.8, phi_wide[-5]), (1.05, 0.55), color=FD)
    note(a, f"equilibrium {mbar_fd:.4f}", (mbar_fd, mbar_fd), (1.35, 0.25), color=FD)
    a.set(xlabel=r"average believed, $\bar m$", ylabel="average created")
    a.set_ylim(0, 2.3)
    title(a, "(a) Over a wide range of beliefs")

    b.plot(near, near, color=REF, lw=1.4, ls="--")
    b.plot(near, phi_near, color=FD, lw=2.2, label="finite differences")
    xs, ys = zip(*PINN_RUN, strict=True)
    b.plot(xs, ys, "o", ms=6, color=PINN, zorder=3, label="PINN evaluations")
    note(b, "1: believed 1.110,\n    created 1.062", PINN_RUN[0], (1.093, 1.072), color=PINN)
    note(b, "2", PINN_RUN[1], (1.050, 1.055), color=PINN)
    note(b, f"3: 1.06498 (FD {mbar_fd:.5f})", PINN_RUN[2], (1.071, 1.049), color=PINN)
    b.set(xlabel=r"average believed, $\bar m$")
    b.set_xlim(1.04, 1.12)
    b.set_ylim(1.04, 1.12)
    b.legend(loc="upper left", fontsize=9)
    title(b, "(b) Near the equilibrium")
    fig.tight_layout()
    fig.savefig(OUT / "phi_map.pdf")
    plt.close(fig)
    lo, hi = phi_wide.min(), phi_wide.max()
    print(f"phi_map: equilibrium {mbar_fd:.7f}; Phi on [0, 2.2] from {lo:.4f} to {hi:.4f}")


def figure_data():
    """The PINN curves of the presentation figures (docs/presentation/guides/figure_data.js)."""
    text = (ROOT / "docs" / "presentation" / "guides" / "figure_data.js").read_text(
        encoding="utf-8"
    )
    return json.loads(text[text.index("{") : text.rindex("}") + 1])


def equilibrium_moments(eq):
    """Per saved time: the population's mean, its average position, and the position at the mean."""
    h, f = eq.hjb, eq.fp
    dx = f.x[1] - f.x[0]
    mass = f.m.sum(axis=1) * dx
    mean = (f.m * f.x).sum(axis=1) * dx / mass
    avg_pi = (f.m * h.pi).sum(axis=1) * dx / mass
    at_mean = np.array([np.interp(mean[n], h.x, h.pi[n]) for n in range(len(h.t))])
    return mean, avg_pi, at_mean


def strategy(p: Params):
    eq = solve_equilibrium(p)
    h = eq.hjb
    mean, _, at_mean = equilibrium_moments(eq)
    D = figure_data()["strategy"]
    xs = np.array(D["x"])
    fig, axes = plt.subplots(1, 3, figsize=(7.4, 2.9), sharey=True)
    for ax, t, label in zip(axes, (0.0, 0.5, 1.0), "abc", strict=True):
        n = int(np.argmin(np.abs(h.t - t)))
        k = int(np.argmin(np.abs(np.array(D["t"]) - t)))
        merton = merton_pi(t, p)
        ax.axhline(merton, color=REF, lw=1.4, ls="--")
        ax.plot(h.x, h.pi[n], color=FD, lw=2.2)
        ax.plot(xs, D["pinn"][k], color=PINN, lw=1.4, ls=(0, (4, 2)))
        ax.axvline(mean[n], color=INK_2, lw=0.8, ls=":")
        ax.set_xlim(-0.5, 2.2)
        ax.set_ylim(0, 2.2)
        ax.set(xlabel=r"wealth $x$")
        title(ax, f"({label}) $t = {t:g}$")
        if t < 1:
            ratio = at_mean[n] / merton
            note(
                ax,
                f"at the average:\n{ratio:.2f} × Merton",
                (mean[n], at_mean[n]),
                (1.15, 0.2),
                color=FD,
            )
        else:
            note(ax, "a cliff at\nthe average", (mean[n] - 0.01, 0.6), (1.25, 0.35), color=FD)
    axes[0].set_ylabel(r"dollars in the stock, $\pi^*$")
    note(axes[0], "Merton", (1.9, merton_pi(0.0, p)), (1.55, 1.75), color=INK_2)
    note(
        axes[0],
        "far behind:\nmore than Merton",
        (-0.35, h.pi[0][np.argmin(np.abs(h.x + 0.35))]),
        (0.05, 1.9),
    )
    axes[1].plot([], [], color=FD, lw=2.2, label="finite differences")
    axes[1].plot([], [], color=PINN, lw=1.4, ls=(0, (4, 2)), label="PINN")
    axes[1].legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(OUT / "strategy.pdf")
    plt.close(fig)
    keep = h.t <= 0.9
    print(
        f"strategy: at the mean {at_mean[keep].min() / merton_pi(h.t[keep], p).max():.3f}.."
        f"{(at_mean[keep] / merton_pi(h.t[keep], p)).max():.3f} x Merton for t <= 0.9"
    )


def crowd(p: Params):
    eq = solve_equilibrium(p)
    h, f = eq.hjb, eq.fp
    mean, avg_pi, at_mean = equilibrium_moments(eq)
    mer = merton_pi(h.t, p)
    D = figure_data()["density"]
    x = f.x
    m0T, s0T = population_mean(p.T, p), np.sqrt(population_var(p.T, p))
    free = np.exp(-0.5 * ((x - m0T) / s0T) ** 2) / (s0T * np.sqrt(2 * np.pi))
    mT = f.m[-1]
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    a.plot(x, free, color=REF, lw=1.4, ls="--")
    a.plot(x, mT, color=FD, lw=2.2)
    a.plot(D["x"], D["pinn"][-1], color=PINN, lw=1.4, ls=(0, (4, 2)))
    a.set_xlim(0.0, 2.2)
    a.set(xlabel=r"wealth at $T$", ylabel="density")
    j = int(np.argmax(mT))
    note(
        a,
        f"pile-up below the\naverage (peak {mT[j]:.1f})",
        (x[j] - 0.01, mT[j] - 0.2),
        (0.02, 3.2),
        color=FD,
    )
    note(a, "then a cliff", (eq.mbar + 0.01, 1.6), (1.3, 2.4), color=FD)
    note(
        a,
        f"no penalty\n(peak {free.max():.1f})",
        (1.45, free[np.argmin(np.abs(x - 1.45))]),
        (1.6, 1.25),
        color=INK_2,
    )
    a.plot([], [], color=FD, lw=2.2, label="finite differences")
    a.plot([], [], color=PINN, lw=1.4, ls=(0, (4, 2)), label="PINN")
    a.legend(loc="upper right", fontsize=8)
    title(a, "(a) Wealth at the end of the year")

    b.axhline(1.0, color=REF, lw=1.4, ls="--")
    b.plot(h.t, avg_pi / mer, color=FD, lw=2.2)
    keep = h.t <= 0.92
    b.plot(h.t[keep], at_mean[keep] / mer[keep], color=FD, lw=1.6, ls=":")
    b.set_ylim(0, 1.1)
    b.set(xlabel=r"time $t$", ylabel="position / Merton")
    note(b, "no penalty: Merton", (0.8, 1.0), (0.45, 0.88), color=INK_2)
    note(
        b,
        "average over the population:\nabout half",
        (0.3, (avg_pi / mer)[np.argmin(np.abs(h.t - 0.3))]),
        (0.05, 0.68),
        color=FD,
    )
    note(
        b,
        "investor at the average:\nabout a third",
        (0.6, (at_mean / mer)[np.argmin(np.abs(h.t - 0.6))]),
        (0.3, 0.12),
        color=FD,
    )
    title(b, "(b) The stock held, relative to Merton")
    fig.tight_layout()
    fig.savefig(OUT / "crowd.pdf")
    plt.close(fig)
    dx = x[1] - x[0]
    below = mT[x < eq.mbar].sum() * dx
    sd = np.sqrt((mT * (x - eq.mbar) ** 2).sum() * dx)
    cdf = np.cumsum(mT) * dx
    q = [x[np.searchsorted(cdf, u)] for u in (0.01, 0.5, 0.99)]
    print(
        f"crowd: mbar {eq.mbar:.4f} (return {100 * (eq.mbar - 1):.1f}%), no penalty {m0T:.4f}; "
        f"peak {mT[j]:.2f} at {x[j]:.3f} vs {free.max():.2f}; below the mean {below:.2f}; "
        f"sd {sd:.3f} vs {s0T:.3f}; quantiles 1/50/99% {q[0]:.2f} {q[1]:.2f} {q[2]:.2f}; "
        f"average position / Merton {(avg_pi / mer).min():.2f}..{(avg_pi / mer).max():.2f}"
    )


LAMBDAS = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]


def sweep(p: Params):
    rows = []
    for lam in LAMBDAS:
        eq = solve_equilibrium(p.with_(lam=lam))
        f = eq.fp
        dx = f.x[1] - f.x[0]
        mT = f.m[-1]
        below = mT[f.x < eq.mbar].sum() * dx
        sd = np.sqrt((mT * (f.x - eq.mbar) ** 2).sum() * dx)
        _, avg_pi, _ = equilibrium_moments(eq)
        rows.append((lam, eq.mbar, below, sd, avg_pi[0] / merton_pi(0.0, p)))
    lam, mb, below, sd, hold = map(np.array, zip(*rows, strict=True))
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 2.9))
    a.plot(lam, 100 * (mb - 1), "o-", color=FD, lw=2.0, ms=4)
    a.set(xlabel=r"penalty strength $\lambda$", ylabel="average return (%)")
    note(
        a, f"no penalty: {100 * (mb[0] - 1):.1f}%", (0, 100 * (mb[0] - 1)), (2.5, 10.5), color=INK_2
    )
    i2 = LAMBDAS.index(2.0)
    note(
        a,
        f"$\\lambda = 2$: {100 * (mb[i2] - 1):.1f}%",
        (2, 100 * (mb[i2] - 1)),
        (3.5, 7.8),
        color=FD,
    )
    title(a, "(a) What the crowd earns")
    b.plot(lam, hold, "o-", color=FD, lw=2.0, ms=4)
    b.plot(lam, below, "s--", color=FD, lw=1.4, ms=3.5)
    b.set_ylim(0, 1.05)
    b.set(xlabel=r"penalty strength $\lambda$", ylabel="share")
    note(
        b,
        "average position / Merton\nat the start",
        (5, hold[LAMBDAS.index(5.0)]),
        (4.5, 0.12),
        color=FD,
    )
    note(
        b, "share ending below\nthe average", (5, below[LAMBDAS.index(5.0)]), (4.5, 0.93), color=FD
    )
    title(b, "(b) How they invest, and where they end")
    fig.tight_layout()
    fig.savefig(OUT / "sweep.pdf")
    plt.close(fig)
    for lam_k, mb_k, below_k, sd_k, hold_k in rows:
        print(
            f"sweep: lam {lam_k:5.2f}  mbar {mb_k:.4f}  return {100 * (mb_k - 1):4.1f}%  "
            f"below {below_k:.2f}  sd {sd_k:.3f}  hold0 {hold_k:.2f}"
        )


def slide_data():
    """The numbers embedded in the class slides (docs/presentation/slides.html): N-player runs."""
    import re

    text = (ROOT / "docs" / "presentation" / "slides.html").read_text(encoding="utf-8")
    block = re.search(r"window\.SLIDEDATA = (\{.*?\});\n/\* slide data: end", text, re.S)
    return json.loads(block.group(1))


# Group statistics of AI's N-player run (notebooks/nplayer_example.ipynb, run "main" at b15e215,
# Monte Carlo of 100 000 investors per N; standard error of the mean about 0.001):
# N, final mean of the game, final mean of the mean-field game at lambda_N.
NPLAYER_MEANS = [
    (2, 1.0856, 1.0850),
    (3, 1.0768, 1.0762),
    (5, 1.0714, 1.0708),
    (10, 1.0672, 1.0677),
    (20, 1.0655, 1.0663),
]
SHADES = ["#f6c3a3", "#f29a68", "#eb6834", "#c4501f", "#8f3812"]  # N = 2, 3, 5, 10, 20


def nplayer(p: Params):
    L = slide_data()["league"]
    x, k = np.array(L["x"]), 0  # t = 0; rivals at the quantiles of the no-penalty population
    mbar_fd = solve_equilibrium(p).mbar
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.4, 3.0))
    a.axhline(merton_pi(0.0, p), color=REF, lw=1.4, ls="--")
    for color, N in zip(SHADES, L["N"], strict=True):
        a.plot(x, L["pi"][str(N)][k], color=color, lw=1.6, label=f"$N = {N}$")
    a.plot(x, L["inf"][k], color=FD, lw=2.0, label="mean field")
    a.axvline(L["M"][k], color=INK_2, lw=0.8, ls=":")
    a.set_xlim(0, 2.2)
    a.set_ylim(0, 1.75)
    a.set(xlabel=r"my wealth $x$", ylabel=r"dollars in the stock, $\pi^*$")
    a.legend(loc="lower left", fontsize=8, ncol=1)
    title(a, "(a) My position at $t = 0$, by group size")

    inv = [1 / N for N, _, _ in NPLAYER_MEANS]
    order = np.argsort(inv)
    mf_x = [0.0] + [inv[i] for i in order]
    mf_y = [mbar_fd] + [NPLAYER_MEANS[i][2] for i in order]
    b.plot(
        mf_x,
        mf_y,
        "o-",
        color=FD,
        lw=1.6,
        ms=4,
        label=r"mean field at $\lambda_N=\lambda(1-1/N)^2$",
    )
    b.errorbar(
        inv,
        [g for _, g, _ in NPLAYER_MEANS],
        yerr=0.001,
        fmt="s",
        color=PINN,
        ms=5,
        capsize=2,
        label="$N$-player game (PINN)",
    )
    for N, g, _ in NPLAYER_MEANS:
        b.annotate(
            f"$N={N}$",
            (1 / N, g),
            xytext=(7, 2),
            textcoords="offset points",
            fontsize=8,
            color=INK_2,
        )
    note(b, f"mean field at $\\lambda$: {mbar_fd:.4f}", (0, mbar_fd), (0.17, 1.0605), color=FD)
    b.set_ylim(1.058, 1.090)
    b.set(xlabel="$1/N$", ylabel="average final wealth")
    b.legend(loc="upper left", fontsize=8)
    title(b, "(b) The group's average")
    fig.tight_layout()
    fig.savefig(OUT / "nplayer.pdf")
    plt.close(fig)
    mins = {N: min(L["pi"][str(N)][k]) for N in L["N"]}
    print("nplayer: minimum position at t = 0:", mins, "mean field", min(L["inf"][k]))


FIGURES = {
    "phi_map": phi_map,
    "strategy": strategy,
    "crowd": crowd,
    "sweep": sweep,
    "nplayer": nplayer,
}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    p = Params.from_yaml(ROOT / "configs" / "base.yaml")
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name](p)


if __name__ == "__main__":
    main()
