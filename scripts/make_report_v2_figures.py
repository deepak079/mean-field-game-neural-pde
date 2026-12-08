"""Make the figures of the report's second version (report/v2/) and check the numbers it quotes.

    python scripts/make_report_v2_figures.py            # everything (about 3 minutes)
    python scripts/make_report_v2_figures.py strategy   # one figure
    python scripts/make_report_v2_figures.py facts      # only the numbers quoted in the text

Nothing is trained here. The finite-difference (FD) solves take seconds and are run again. The
networks are loaded from where the repo's runs saved them (results/ is git-ignored, so these runs
must exist on the machine):

    results/results_notebook/   the PINN mean-field runs of notebooks/results_pinn_vs_fd.ipynb
    results/nplayer/main/       the N-player runs of scripts/run_nplayer.py (configs/nplayer.yaml)

Rules of the figures: the PINN is always the solid blue line and FD the dashed orange one; grey
is the case without the penalty. Every number printed by `facts` is saved in
report/v2/numbers.json, so the text of the report can be checked against it. The slowest part,
the cost of ignoring the group (a Monte Carlo of about a minute), is cached in
report/v2/league_costs.json: delete that file to compute it again.
"""

import json
import sys
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import font_manager
from scipy.stats import norm

from mfg.benchmarks import (
    lambda_n,
    merton_pi,
    merton_value,
    population_mean,
    population_var,
)
from mfg.fd import phi as fd_phi
from mfg.fd import solve_equilibrium, solve_hjb
from mfg.montecarlo import simulate_games
from mfg.params import Params
from mfg.pinn.hjb import ValueNetSettings
from mfg.pinn.hjb import sample_batch as value_batch
from mfg.pinn.nets import pick_device
from mfg.pinn.nplayer import MertonRivals, PointSettings, ShortfallTerminal, _group, seats
from mfg.pinn.nplayer import sample_batch as league_batch
from mfg.pinn.nplayer_io import load_solution
from mfg.utility import pi_terminal, utility

# A harmless notice PyTorch prints the first time it differentiates on a GPU.
warnings.filterwarnings("ignore", message="Attempting to run cuBLAS")

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "report" / "v2"
OUT = REPORT / "figures"
NUMBERS = REPORT / "numbers.json"
COSTS = REPORT / "league_costs.json"  # made by league_costs()
PINN_RUN = ROOT / "results" / "results_notebook" / "pinn_equilibrium.pt"
LEAGUE = ROOT / "results" / "nplayer" / "main"
LEAGUE_N = [2, 3, 5, 10, 20]

# ---------------------------------------------------------------- the look of the figures

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
PINN = "#257de0"  # the networks: always the solid line
FD = "#f47230"  # finite differences: always the dashed reference
REF = "#8a8a8a"  # without the penalty (Merton, the bell curve)
AQUA, YELLOW = "#00b894", "#f2a600"  # third and fourth series, only in the loss figure
# One blue per group size, light to dark (checked with the dataviz palette validator).
N_COLOR = {2: "#84b9f3", 3: "#519ced", 5: "#257de0", 10: "#1b64be", 20: "#0e3d7e"}
DASH = (0, (4, 2))
WIDTH = 6.5  # inches: the text width of the report, so the fonts are not rescaled


def set_style():
    """Small serif text in the report's own font (Latin Modern, from MiKTeX if it is there),
    thin axes, a light grid and no frame around legends."""
    lm = Path.home() / "AppData/Local/Programs/MiKTeX/fonts/opentype/public/lm"
    family = "DejaVu Serif"
    for name in ("lmroman10-regular", "lmroman10-italic", "lmroman10-bold"):
        if (lm / f"{name}.otf").exists():
            font_manager.fontManager.addfont(lm / f"{name}.otf")
            family = font_manager.FontProperties(fname=lm / "lmroman10-regular.otf").get_name()
    plt.rcParams.update(
        {
            "font.family": family,
            "mathtext.fontset": "cm",
            "font.size": 9,
            "axes.titlesize": 9.5,
            "axes.labelsize": 9,
            "xtick.labelsize": 8,
            "ytick.labelsize": 8,
            "legend.fontsize": 8,
            "axes.edgecolor": "#bdbdbd",
            "axes.linewidth": 0.7,
            "axes.labelcolor": INK,
            "text.color": INK,
            "xtick.color": MUTED,
            "ytick.color": MUTED,
            "xtick.major.width": 0.6,
            "ytick.major.width": 0.6,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.color": GRID,
            "grid.linewidth": 0.6,
            "axes.axisbelow": True,
            "legend.frameon": False,
            "lines.linewidth": 1.8,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.03,
            # Glyph outlines: an OpenType font as Type 42 is not valid in every viewer.
            "pdf.fonttype": 3,
        }
    )


def panel_title(ax, text):
    """Panel title on the left, like '(a) At the start of the year'."""
    ax.set_title(text, loc="left", color=INK)


def label(ax, text, xy, xytext, ha="left", va="center", line=True):
    """A short direct label, in ink, with a thin leader line to the thing it names."""
    arrow = dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2) if line else None
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=8, color=INK, ha=ha, va=va, arrowprops=arrow)


def save(fig, name):
    """Save a figure as a PDF in report/v2/figures/."""
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)
    print(f"saved report/v2/figures/{name}.pdf")


# ---------------------------------------------------------------- data shared by several figures

_cache = {}


def cached(name, compute):
    """Compute something once per run (FD equilibria, loaded networks, the Monte Carlo)."""
    if name not in _cache:
        _cache[name] = compute()
    return _cache[name]


def params():
    return cached("p", lambda: Params.from_yaml(ROOT / "configs" / "base.yaml"))


def fd_equilibrium(lam=None):
    """The FD equilibrium at penalty strength lam (default: the config's, 2)."""
    p = params() if lam is None else params().with_(lam=lam)
    return cached(("fd", p.lam), lambda: solve_equilibrium(p))


def pinn_equilibrium():
    """The saved PINN equilibrium search: its three evaluations of Phi and the final networks."""
    if not PINN_RUN.exists():
        sys.exit(f"{PINN_RUN} is missing: run notebooks/results_pinn_vs_fd.ipynb once to train it.")
    return cached(
        "pinn", lambda: torch.load(PINN_RUN, map_location=pick_device(), weights_only=False)
    )


def league_json(name):
    return json.loads((LEAGUE / "analysis" / f"{name}.json").read_text(encoding="utf-8"))


def league_solution(N):
    """The trained N-player network of the main run, as an object with .position(t, x, y)."""
    return cached(
        ("league", N), lambda: load_solution(LEAGUE / f"N{N:02d}_seed0" / "final.pt", pick_device())
    )


def league_costs():
    """What ignoring the group costs one investor, in percent of the equilibrium utility, with its
    Monte Carlo error: [mean, standard error] for every N and for each of the two rules (the
    no-penalty position and the mean-field rule). These are the games of the repo's analysis,
    played again (same seed, so the means are the saved ones) because the analysis did not keep
    the error. About a minute; cached in league_costs.json."""
    if COSTS.exists():
        return json.loads(COSTS.read_text(encoding="utf-8"))
    p, mean_field = params(), fd_equilibrium()
    rules = {
        "merton": lambda t, x, y: merton_pi(t, p) + 0 * x,
        "mean_field": lambda t, x, y: mean_field.hjb.position(t, x),
    }
    out = {}
    for N in LEAGUE_N:
        position, n_games = league_solution(N).position, 100_000 // N
        base = simulate_games(position, p, N, n_games, 400, 7).X_T
        own = utility(base[:, 0], base.mean(axis=1), p)
        out[str(N)] = {}
        for name, rule in rules.items():
            other = simulate_games(position, p, N, n_games, 400, 7, deviant=rule).X_T
            lost = 100 * (own - utility(other[:, 0], other.mean(axis=1), p)) / -own.mean()
            out[str(N)][name] = [float(lost.mean()), float(lost.std(ddof=1) / np.sqrt(n_games))]
    COSTS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    return out


def simulate_population(position, p, n=100_000, steps=400, seed=7, n_paths=300):
    """Monte Carlo of n investors who all follow position(t, x), by Euler steps of the wealth
    equation from X_0 ~ m_0. Returns the final wealths, the first n_paths paths (one row per
    step) and the average position of the population at every step."""
    rng = np.random.default_rng(seed)
    dt = p.T / steps
    x = rng.normal(p.m0_mean, p.m0_std, n)
    paths, held, mean = [x[:n_paths].copy()], [], [x.mean()]
    for k in range(steps):
        pi = np.clip(position(k * dt, np.clip(x, p.x_min, p.x_max)), 0.0, 10.0)
        held.append(pi.mean())
        x = x + (p.r * x + pi * (p.mu - p.r)) * dt + p.sigma * pi * np.sqrt(dt) * rng.normal(size=n)
        paths.append(x[:n_paths].copy())
        mean.append(x.mean())
    return {
        "X_T": x,
        "paths": np.array(paths),
        "t": np.arange(steps + 1) * dt,
        "held": np.array(held),
        "mean": np.array(mean),
    }


def pinn_population():
    """The Monte Carlo of the base game under the strategy the value network learned."""
    net = pinn_equilibrium()["responses"][-1].value
    return cached("mc", lambda: simulate_population(net.position, params()))


def density_stats(x, m, bar):
    """Mean, standard deviation and share below `bar` of a density m on the grid x."""
    mass = np.trapezoid(m, x)
    mean = np.trapezoid(x * m, x) / mass
    sd = np.sqrt(np.trapezoid((x - mean) ** 2 * m, x) / mass)
    below = np.trapezoid(np.where(x < bar, m, 0.0), x) / mass
    return mean, sd, below


def population_moments(eq):
    """From an FD equilibrium, at every saved time: the population's mean, its average position
    and the position of an investor who sits exactly at the mean."""
    h, f = eq.hjb, eq.fp
    mass = f.m.sum(axis=1)
    mean = (f.m * f.x).sum(axis=1) / mass
    average_position = (f.m * h.pi).sum(axis=1) / mass
    at_mean = np.array([np.interp(mean[n], h.x, h.pi[n]) for n in range(len(h.t))])
    return mean, average_position, at_mean


# ---------------------------------------------------------------- the numbers of the text


def facts():
    """Recompute every number the report quotes, print it and save it in numbers.json."""
    p = params()
    out = {}

    # Without the penalty (closed forms).
    out["merton_pi_0"], out["merton_pi_T"] = float(merton_pi(0.0, p)), float(merton_pi(p.T, p))
    out["free_mean_T"] = float(population_mean(p.T, p))
    out["free_sd_T"] = float(np.sqrt(population_var(p.T, p)))

    # FD against the closed forms at lam = 0, where the population lives (x in [0, 2.2]).
    p0 = p.with_(lam=0.0)
    h0 = solve_hjb(p0, out["free_mean_T"])
    lives = (h0.x >= 0.0) & (h0.x <= 2.2)
    tt, xx = np.meshgrid(h0.t, h0.x[lives], indexing="ij")
    out["fd_lam0_V_error"] = float(np.abs(h0.V[:, lives] / merton_value(tt, xx, p0) - 1).max())
    out["fd_lam0_pi_error"] = float(np.abs(h0.pi[:, lives] - merton_pi(tt, p0)).max())
    out["fd_lam0_mbar"] = float(fd_equilibrium(0.0).mbar)

    # FD equilibrium at lam = 2 on four grids.
    out["fd_refinement"] = {
        f"{nx}x{nx // 2}": float(solve_equilibrium(p, nx, nx // 2).mbar)
        for nx in (200, 400, 800, 1600)
    }
    eq = fd_equilibrium()
    out["fd_mbar"] = float(eq.mbar)
    out["fd_phi_slope"] = float((fd_phi(p, eq.mbar + 0.005) - fd_phi(p, eq.mbar - 0.005)) / 0.01)

    # The PINN equilibrium search (saved run) against FD.
    run = pinn_equilibrium()
    out["pinn_mbar"] = float(run["mbar"])
    out["pinn_minutes"] = run["seconds"] / 60
    out["pinn_evaluations"] = [
        {
            "belief": float(r.mbar),
            "phi_pinn": float(r.phi),
            "phi_fd": float(fd_phi(p, float(r.mbar))),
            "minutes": r.seconds / 60,
        }
        for r in run["responses"]
    ]
    out["pinn_mbar_error"] = out["pinn_mbar"] - out["fd_mbar"]
    out["pinn_mbar_error_percent"] = 100 * abs(out["pinn_mbar_error"]) / out["fd_mbar"]

    # The PINN strategy and value against FD at the equilibrium, where the population lives.
    net = run["responses"][-1].value
    tt, xx = np.meshgrid(np.linspace(0, p.T, 101), np.linspace(0.0, 2.2, 221), indexing="ij")
    gap = np.abs(net.position(tt, xx) - eq.hjb.position(tt, xx))
    out["pinn_pi_error_t09"] = float(gap[tt <= 0.9].max())
    out["pinn_pi_error_mean_t09"] = float(gap[tt <= 0.9].mean())
    out["pinn_V_error"] = float(np.abs(net.value(tt, xx) / eq.hjb.value(tt, xx) - 1).max())

    # The value network without the penalty against the closed form is in the repo's tests and
    # docstring (V within 0.2%, pi* within 0.012); it is not retrained here.

    # Monte Carlo under the learned strategy (the check the problem statement asks for).
    mc = pinn_population()
    X = mc["X_T"]
    out["mc_n"] = len(X)
    out["mc_mean"], out["mc_se"] = float(X.mean()), float(X.std() / np.sqrt(len(X)))
    out["mc_sd"] = float(X.std())
    out["mc_below"] = float((X < out["pinn_mbar"]).mean())
    out["mc_held_over_merton"] = [
        float(v) for v in (mc["held"] / merton_pi(mc["t"][:-1], p))[[0, 100, 200, 300, 399]]
    ]

    # What the equilibrium looks like (FD, default grid).
    mean, average_position, at_mean = population_moments(eq)
    mer = merton_pi(eq.hjb.t, p)
    early = eq.hjb.t <= 0.9
    out["at_mean_over_merton"] = [
        float((at_mean / mer)[early].min()),
        float((at_mean / mer)[early].max()),
    ]
    out["average_over_merton"] = [
        float((average_position / mer).min()),
        float((average_position / mer).max()),
    ]
    out["average_position_0"] = float(average_position[0])
    x, mT = eq.fp.x, eq.fp.m[-1]
    _, sd, below = density_stats(x, mT, eq.mbar)
    out["fd_sd_T"], out["fd_below"] = float(sd), float(below)
    out["fd_peak"], out["fd_peak_x"] = float(mT.max()), float(x[mT.argmax()])
    out["pi_T_just_below"] = float(pi_terminal(eq.mbar - 1e-9, eq.mbar, p))
    out["pi_far_below_t0"] = float(np.ravel(eq.hjb.position(0.0, -0.5))[0])
    # The PINN density at T.
    dens = run["responses"][-1].density
    xs = np.linspace(-0.5, 2.6, 3101)
    mP = dens.density(p.T, xs)
    _, sdP, belowP = density_stats(xs, mP, out["pinn_mbar"])
    out["pinn_sd_T"], out["pinn_below"], out["pinn_peak"] = (
        float(sdP),
        float(belowP),
        float(mP.max()),
    )
    out["pinn_mass_T"] = float(np.trapezoid(mP, xs))

    # The sweep over the penalty strength (FD).
    out["sweep"] = []
    for lam in (0.0, 0.5, 1.0, 2.0, 5.0, 10.0):
        e = fd_equilibrium(lam)
        _, sd, below = density_stats(e.fp.x, e.fp.m[-1], e.mbar)
        _, average_position, _ = population_moments(e)
        out["sweep"].append(
            {
                "lam": lam,
                "mbar": float(e.mbar),
                "sd": float(sd),
                "below": float(below),
                "held_0_over_merton": float(average_position[0] / merton_pi(0.0, p)),
            }
        )

    # The N-player game: the table of the analysis and the checks.
    table = {row["N"]: row for row in league_json("table")}
    refs, summary = league_json("references"), league_json("summary")
    out["league"] = []
    for N in LEAGUE_N:
        row, ref, extra = table[N], refs["lam_N"][str(N)], summary["extra_checks"][f"N{N}_seed0"]
        status = json.loads(
            (LEAGUE / f"N{N:02d}_seed0" / "status.json").read_text(encoding="utf-8")
        )
        out["league"].append(
            {
                "N": N,
                "lam_N": float(lambda_n(p.lam, N)),
                "rounds": row["rounds"],
                "deltas": status["deltas"],
                "minutes": row["minutes"],
                "mean": row["mean"],
                "mean_se": row["mean_stderr"],
                "mean_field_lam_N": ref["mbar"],
                "sd": row["std"],
                "sd_mean_field_lam_N": ref["std"],
                "cost_merton_percent": 100
                * extra["cost_of_playing_merton"]
                / -extra["c5_mean_utility"],
                "cost_mean_field_percent": 100
                * extra["cost_of_playing_mean_field"]
                / -extra["c5_mean_utility"],
                # The same two costs played again here, as [mean, standard error].
                "cost_merton_again": league_costs()[str(N)]["merton"],
                "cost_mean_field_again": league_costs()[str(N)]["mean_field"],
                "c5_gap_percent": 100 * abs(extra["c5_mean_value"] / extra["c5_mean_utility"] - 1),
                "c5_passed": extra["c5_passed"],
            }
        )
    out["league_c2"] = summary["c2"]
    # At t = T the rule is known exactly: the network's mean error there, away from the kink,
    # after the last round (saved by the training in history.json).
    out["league_terminal_error"] = {}
    for N in LEAGUE_N:
        history = json.loads(
            (LEAGUE / f"N{N:02d}_seed0" / "history.json").read_text(encoding="utf-8")
        )
        out["league_terminal_error"][N] = history[-1]["c3"]["mean_away"]
    # The bottom of the dip of the rule at t = 0 (rivals at the population's quantiles).
    x = np.linspace(0.0, 2.2, 441)
    out["league_dip"] = {
        N: float(
            rule_on_grid(
                league_solution(N), N, 0.0, x, quantile_rivals(N, p.m0_mean, p.m0_std)
            ).min()
        )
        for N in LEAGUE_N
    }
    out["league_dip"]["mean_field"] = float(eq.hjb.position(0.0, x).min())

    # Does the lower edge matter? The same HJB with the edge at -3 instead of -1 (same step).
    wide = solve_hjb(p.with_(x_min=-3.0), eq.mbar, nx=1200)
    tt, xx = np.meshgrid(np.linspace(0, p.T, 101), np.linspace(0.0, 2.2, 221), indexing="ij")
    out["edge_sensitivity"] = float(np.abs(wide.position(tt, xx) - eq.hjb.position(tt, xx)).max())

    # The value network without the penalty against the closed form (network saved by the
    # results notebook: default training, 10 000 Adam steps).
    budgets = torch.load(
        ROOT / "results" / "results_notebook" / "value_nets_by_budget_lam0.pt",
        map_location=pick_device(),
        weights_only=False,
    )
    net0 = budgets[4][0]
    out["pinn_lam0_pi_error"] = float(np.abs(net0.position(tt, xx) - merton_pi(tt, p0)).max())
    out["pinn_lam0_V_error"] = float(
        np.abs(net0.value(tt, xx) / merton_value(tt, xx, p0) - 1).max()
    )

    # The density network against FD at a few times (largest difference, and the FD peak).
    xs = np.linspace(0.0, 2.2, 2201)
    out["density_error"] = {
        f"{t:g}": [
            float(np.abs(dens.density(t, xs) - eq.fp.density(t, xs)).max()),
            float(eq.fp.density(t, xs).max()),
        ]
        for t in (0.25, 0.5, 0.75, 0.9, 1.0)
    }
    # The range of Phi over every expectation from 0 to 2.2, and the time of an FD equilibrium.
    values = [fd_phi(p, m) for m in np.linspace(0.0, 2.2, 23)]
    out["phi_range"] = [float(min(values)), float(max(values))]
    import time

    start = time.perf_counter()
    solve_equilibrium(p)
    out["fd_seconds"] = time.perf_counter() - start
    out["value_net_weights"] = sum(w.numel() for w in net.net.parameters())
    out["league_net_weights"] = sum(w.numel() for w in league_solution(5).net.parameters())

    NUMBERS.write_text(json.dumps(out, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=1))


# ---------------------------------------------------------------- the base game


def fig_utility():
    """The final utility against final wealth, with and without the penalty: the kink at the
    average."""
    p = params()
    bar = fd_equilibrium().mbar
    x = np.linspace(0.3, 2.0, 400)
    plain, full = utility(x, bar, p.with_(lam=0.0)), utility(x, bar, p)
    fig, ax = plt.subplots(figsize=(3.05, 2.25))
    ax.fill_between(x, full, plain, where=x <= bar, color="#dcdcdc", lw=0)
    ax.plot(x, plain, color=REF, ls=":", lw=1.4)
    ax.plot(x, full, color=INK, lw=1.8)
    ax.axvline(bar, color=MUTED, lw=0.7, ls=":")
    ax.set(
        xlabel="final wealth $x$",
        ylabel="utility $U(x, \\bar m)$",
        xlim=(0.3, 2.0),
        ylim=(-1.45, 0.0),
    )
    ax.text(bar + 0.025, -0.05, "the average $\\bar m$", fontsize=8, color=MUTED, va="top")
    label(ax, "without the penalty,\n$-e^{-\\gamma x}$", (0.5, -np.exp(-0.5)), (0.36, -0.2))
    label(ax, "the penalty\n$\\frac{\\lambda}{2}(\\bar m - x)^2$", (0.62, -0.78), (1.22, -0.78))
    label(ax, "with the penalty", (0.45, float(utility(0.45, bar, p))), (1.22, -1.2))
    save(fig, "utility")


def fig_points():
    """(a) The points of one training step of the value network, drawn by the repo's own sampler.
    (b) The four parts of its loss during the first training of the equilibrium search."""
    p = params()
    run = pinn_equilibrium()
    first = run["responses"][0]
    s = ValueNetSettings()
    torch.manual_seed(3)
    batch = value_batch(p, float(first.mbar), s, "cpu")
    t, x = batch["t"].numpy().ravel(), batch["x"].numpy().ravel()
    n_in, n_T = batch["n_inside"], batch["n_terminal"]

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.75), gridspec_kw={"width_ratios": [1.0, 1.0]}
    )
    a.scatter(t[:n_in], x[:n_in], s=1.1, color=PINN, alpha=0.55, lw=0, rasterized=True)
    a.scatter(t[n_in : n_in + n_T], x[n_in : n_in + n_T], s=1.6, color=INK, lw=0, rasterized=True)
    a.scatter(t[n_in + n_T :], x[n_in + n_T :], s=2.2, color=INK, lw=0, rasterized=True)
    box = plt.Rectangle(
        (p.T - s.kink_dt, first.mbar - s.kink_dx),
        s.kink_dt,
        2 * s.kink_dx,
        fill=False,
        ec=INK,
        lw=0.8,
    )
    a.add_patch(box)
    a.set(xlabel="time $t$", ylabel="wealth $x$", xlim=(-0.02, 1.02), ylim=(-1.12, 3.12))
    a.set_yticks([-1, 0, 1, 2, 3])
    a.grid(False)
    note = dict(fontsize=8, color=INK, bbox=dict(fc="white", ec="none", pad=1.5, alpha=0.9))
    a.text(0.36, 2.25, "inside: 4000 points,\nthe equation", ha="center", **note)
    a.annotate(
        "1000 more where the\nstrategy changes fastest",
        xy=(p.T - s.kink_dt, first.mbar + 0.1),
        xytext=(0.42, 0.25),
        ha="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6),
        **note,
    )
    a.annotate(
        "at $t = T$: 1000 points,\nthe final utility",
        xy=(1.0, 2.35),
        xytext=(0.7, 1.55),
        ha="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6),
        **note,
    )
    a.annotate(
        "edges: 200 points each,\nknown values",
        xy=(0.3, -1.0),
        xytext=(0.36, -0.45),
        ha="center",
        arrowprops=dict(arrowstyle="-", color=INK, lw=0.6),
        **note,
    )
    panel_title(a, "(a) The points of one training step")

    h = first.value.history
    step = np.array(h["step"])
    colors = {"total": INK, "equation": PINN, "slopes": AQUA, "edges": YELLOW, "terminal": MUTED}
    names = {"terminal": "final values"}
    for name, color in colors.items():
        b.plot(
            step,
            h[name],
            color=color,
            lw=1.6 if name == "total" else 1.3,
            label=names.get(name, name),
        )
    b.axvline(s.adam_steps, color=MUTED, lw=0.7, ls=":")
    b.text(
        s.adam_steps - 150, 0.04, "L-BFGS\nstarts", fontsize=8, color=MUTED, ha="right", va="bottom"
    )
    b.set_yscale("log")
    b.set(xlabel="training step", ylabel="loss", xlim=(0, 10700), ylim=(1e-6, 100))
    b.set_xticks([0, 2500, 5000, 7500, 10000])
    b.legend(loc="upper right", ncol=2, columnspacing=1.2, handlelength=1.8)
    panel_title(b, "(b) The loss, part by part")
    fig.tight_layout(w_pad=2.0)
    save(fig, "points")


def fig_phi_map():
    """The map Phi from the average investors expect to the average they create. (a) Over a wide
    range, by FD. (b) The three evaluations of the PINN search. (c) Close-up of the crossing: the
    networks' Phi is a little low, so they meet the diagonal a little to the left."""
    p = params()
    eq, run = fd_equilibrium(), pinn_equilibrium()
    wide = np.linspace(0.0, 2.2, 23)
    near = np.linspace(1.055, 1.115, 13)
    zoom = np.linspace(1.0643, 1.0659, 5)  # Phi is almost a straight line this close
    phi_wide = np.array([fd_phi(p, m) for m in wide])
    phi_near = np.array([fd_phi(p, m) for m in near])
    phi_zoom = np.array([fd_phi(p, m) for m in zoom])
    xs = [float(r.mbar) for r in run["responses"]]
    ys = [float(r.phi) for r in run["responses"]]
    expected = "average expected, $\\bar m$"

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.5))
    a.plot(wide, wide, color=REF, lw=1.0)
    a.plot(wide, phi_wide, color=FD, ls=DASH)
    a.plot([eq.mbar], [eq.mbar], "o", ms=4.5, color=FD, zorder=3)
    a.set(xlabel=expected, ylabel="average created, $\\Phi(\\bar m)$", xlim=(0, 2.2), ylim=(0, 2.2))
    a.set_aspect("equal")
    label(a, "created =\nexpected", (1.75, 1.75), (1.3, 2.05), ha="center")
    label(a, "$\\Phi$: almost flat", (0.4, float(np.interp(0.4, wide, phi_wide))), (0.1, 1.6))
    label(a, "equilibrium", (eq.mbar, eq.mbar), (1.6, 0.5), ha="center")
    panel_title(a, "(a) Every expectation")

    b.plot(near, near, color=REF, lw=1.0)
    b.plot(near, phi_near, color=FD, ls=DASH, label="finite differences")
    b.plot(xs, ys, "o", ms=4.5, color=PINN, zorder=3, label="networks")
    offsets = ((0.0, 0.01), (-0.008, 0.009), (0.007, -0.009))  # where the numbers 1, 2, 3 go
    for k, ((x0, y0), (dx, dy)) in enumerate(zip(zip(xs, ys, strict=True), offsets, strict=True)):
        label(b, str(k + 1), (x0, y0), (x0 + dx, y0 + dy), ha="center")
    b.set(xlabel=expected, xlim=(1.055, 1.115), ylim=(1.055, 1.115))
    b.set_aspect("equal")
    b.set_xticks([1.06, 1.08, 1.10])
    b.set_yticks([1.06, 1.08, 1.10])
    b.legend(loc="upper left", handlelength=1.6)
    panel_title(b, "(b) The search")

    # (c) The last evaluation of the networks and the finite-difference crossing.
    c.plot(zoom, zoom, color=REF, lw=1.0)
    c.plot(zoom, phi_zoom, color=FD, ls=DASH)
    c.plot([eq.mbar], [eq.mbar], "o", ms=4.5, color=FD, zorder=3)
    c.plot([xs[-1]], [ys[-1]], "o", ms=4.5, color=PINN, zorder=3)
    gap = dict(arrowstyle="<->", color=MUTED, lw=0.7, shrinkA=0, shrinkB=0)
    above = float(np.interp(xs[-1], zoom, phi_zoom))  # the FD curve right above the networks' point
    c.annotate("", xy=(xs[-1], above), xytext=(xs[-1], ys[-1] + 0.00003), arrowprops=gap)
    label(
        c,
        "networks' $\\Phi$:\na little low",
        (xs[-1] - 0.00001, (above + ys[-1]) / 2),
        (1.06445, 1.06565),
    )
    level = 1.06462  # the two crossings, compared along a line below them
    c.annotate("", xy=(xs[-1], level), xytext=(eq.mbar, level), arrowprops=gap)
    for x0 in (xs[-1], eq.mbar):
        c.plot([x0, x0], [level, x0], color=MUTED, lw=0.5, ls=":")
    c.text(
        (xs[-1] + eq.mbar) / 2,
        level - 0.00006,
        f"{100 * (eq.mbar - xs[-1]) / eq.mbar:.3f}%",
        ha="center",
        va="top",
        fontsize=8,
    )
    c.set(xlabel=expected, xlim=(zoom[0], zoom[-1]), ylim=(zoom[0], zoom[-1]))
    c.set_aspect("equal")
    ticks = [1.0645, 1.0650, 1.0655]
    c.set_xticks(ticks, [f"{v:.4f}" for v in ticks])
    c.set_yticks(ticks, [f"{v:.4f}" for v in ticks])
    panel_title(c, "(c) At the crossing")
    fig.tight_layout(w_pad=1.2)
    save(fig, "phi_map")


def fig_strategy():
    """The optimal position at the start, the middle and the end of the year: PINN (solid), FD
    (dashed) and the position without the penalty; shaded, where 98% of the investors are."""
    p = params()
    eq = fd_equilibrium()
    net = pinn_equilibrium()["responses"][-1].value
    mean, _, at_mean = population_moments(eq)
    x = np.unique(np.concatenate([np.linspace(-0.5, 2.3, 281), np.linspace(0.95, 1.2, 251)]))
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.55), sharey=True)
    for ax, t, name in zip(
        axes,
        (0.0, 0.5, 1.0),
        ("(a) Start of the year", "(b) Mid-year", "(c) End of the year"),
        strict=True,
    ):
        n = int(np.argmin(np.abs(eq.hjb.t - t)))
        cdf = np.cumsum(eq.fp.m[n]) * eq.fp.dx
        low, high = np.interp([0.01, 0.99], cdf, eq.fp.x)
        ax.axvspan(low, high, color="#f1f1f1", lw=0)
        ax.axhline(merton_pi(t, p), color=REF, lw=1.2, ls=":")
        ax.plot(x, net.position(t, x), color=PINN, label="PINN")
        ax.plot(x, eq.hjb.position(t, x), color=FD, ls=DASH, lw=1.4, label="finite differences")
        ax.axvline(mean[n], color=MUTED, lw=0.7, ls=":")
        ax.set(xlabel="wealth $x$", xlim=(-0.5, 2.3), ylim=(0, 2.25))
        panel_title(ax, f"{name}, $t = {t:g}$")
    axes[0].set_ylabel("dollars in the stock, $\\pi^*$")
    label(axes[0], "no penalty", (1.9, merton_pi(0.0, p)), (1.72, 1.9), ha="center")
    label(
        axes[0],
        "far behind:\nmore",
        (-0.3, float(np.ravel(eq.hjb.position(0.0, -0.3))[0])),
        (0.05, 2.05),
        ha="center",
    )
    label(
        axes[0], "at the average:\nabout a third", (mean[0], at_mean[0]), (0.12, 0.3), ha="center"
    )
    label(axes[2], "a cliff at\nthe average", (eq.mbar - 0.012, 0.75), (1.75, 0.5), ha="center")
    axes[1].legend(loc="lower left", handlelength=2.2, borderaxespad=0.2)
    fig.tight_layout(w_pad=1.0)
    save(fig, "strategy")


BLUES = matplotlib.colors.LinearSegmentedColormap.from_list(
    "blues", ["#ffffff", "#cce3fd", "#84b9f3", "#257de0", "#0e3d7e"]
)
ORANGES = ["#f7a273", "#ee7b3a", "#cf5c1c", "#a04410", "#6e2c06"]  # light to dark, validated


def fig_crowd():
    """(a) The wealth density over the year (density network) with a few simulated investors.
    (b) The density at the end: PINN, FD, the simulation, and the bell curve without the penalty."""
    p = params()
    eq = fd_equilibrium()
    dens = pinn_equilibrium()["responses"][-1].density
    mc = pinn_population()
    t, x = np.linspace(0, p.T, 121), np.linspace(0.2, 2.2, 401)
    tt, xx = np.meshgrid(t, x, indexing="ij")
    m = dens.density(tt, xx)

    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.8), gridspec_kw={"width_ratios": [1.08, 1.0]}
    )
    mesh = a.pcolormesh(t, x, m.T, cmap=BLUES, vmin=0, vmax=3.5, shading="gouraud", rasterized=True)
    a.plot(mc["t"], mc["paths"][:, :22], color=INK, lw=0.45, alpha=0.5)
    a.plot(mc["t"], mc["mean"], color=INK, lw=1.4, ls=DASH)
    a.set(xlabel="time $t$", ylabel="wealth $x$", xlim=(0, 1), ylim=(0.2, 2.2))
    a.grid(False)
    a.text(0.04, mc["mean"][0] + 0.86, "22 simulated investors", fontsize=8, color=INK)
    label(a, "the average", (0.55, mc["mean"][220]), (0.42, 0.38), ha="center")
    bar = fig.colorbar(mesh, ax=a, pad=0.02, aspect=28)
    bar.set_label("density of investors", fontsize=8)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, length=2)
    panel_title(a, "(a) The crowd over the year")

    xs = np.linspace(0.2, 2.2, 801)
    free_mean, free_sd = population_mean(p.T, p), np.sqrt(population_var(p.T, p))
    b.hist(
        mc["X_T"],
        bins=np.arange(0.2, 2.2001, 0.025),
        density=True,
        color="#cce3fd",
        lw=0,
        label="simulation",
    )
    b.plot(xs, norm.pdf(xs, free_mean, free_sd), color=REF, lw=1.2, ls=":", label="no penalty")
    b.plot(xs, dens.density(p.T, xs), color=PINN, label="PINN")
    b.plot(xs, eq.fp.density(p.T, xs), color=FD, ls=DASH, lw=1.4, label="finite differences")
    b.axvline(eq.mbar, color=MUTED, lw=0.7, ls=":")
    b.set(xlabel="wealth at the end of the year", ylabel="density", xlim=(0.2, 2.2), ylim=(0, 4.6))
    handles, names = b.get_legend_handles_labels()
    order = [names.index(k) for k in ("PINN", "finite differences", "simulation", "no penalty")]
    b.legend(
        [handles[i] for i in order], [names[i] for i in order], loc="upper right", handlelength=2.2
    )
    label(b, "pile-up just below\nthe average", (1.0, 3.0), (0.56, 3.6), ha="center")
    panel_title(b, "(b) Wealth at the end of the year")
    fig.tight_layout(w_pad=1.6)
    save(fig, "crowd")


SWEEP = [0.0, 0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 5.0, 7.5, 10.0]


def fig_sweep():
    """The equilibrium for penalty strengths from 0 to 10 (FD), with the PINN at lam = 2:
    (a) the average return, (b) the spread of final wealth, (c) the final densities."""
    p = params()
    run = pinn_equilibrium()
    rows = []
    for lam in SWEEP:
        e = fd_equilibrium(lam)
        _, sd, _ = density_stats(e.fp.x, e.fp.m[-1], e.mbar)
        rows.append((lam, e.mbar, sd))
    lam, mbar, sd = map(np.array, zip(*rows, strict=True))
    xs = np.linspace(-0.5, 2.6, 3101)
    _, pinn_sd, _ = density_stats(xs, run["responses"][-1].density.density(p.T, xs), run["mbar"])

    fig, (a, b, c) = plt.subplots(1, 3, figsize=(WIDTH, 2.35))
    a.plot(
        lam,
        100 * (mbar - 1),
        color=FD,
        ls=DASH,
        lw=1.4,
        marker="o",
        ms=2.6,
        label="finite differences",
    )
    a.plot([2.0], [100 * (run["mbar"] - 1)], "o", ms=5.5, color=PINN, label="PINN", zorder=3)
    a.set(xlabel="penalty strength $\\lambda$", ylabel="average return (%)", ylim=(4.5, 11.6))
    a.legend(loc="upper right", handlelength=2.2)
    panel_title(a, "(a) What the crowd earns")

    b.plot(lam, sd, color=FD, ls=DASH, lw=1.4, marker="o", ms=2.6)
    b.plot([2.0], [pinn_sd], "o", ms=5.5, color=PINN, zorder=3)
    b.set(xlabel="penalty strength $\\lambda$", ylabel="spread of final wealth", ylim=(0.24, 0.375))
    panel_title(b, "(b) How unequal it ends")

    x = np.linspace(0.3, 2.0, 681)
    for value, color in zip((0.0, 1.0, 2.0, 5.0, 10.0), ORANGES, strict=True):
        e = fd_equilibrium(value)
        c.plot(x, e.fp.density(p.T, x), color=color, lw=1.2)
    c.set(xlabel="final wealth", ylabel="density", xlim=(0.5, 1.7), ylim=(0, 12.5))
    label(
        c,
        "$\\lambda = 0$",
        (1.4, float(np.ravel(fd_equilibrium(0.0).fp.density(p.T, 1.4))[0])),
        (1.45, 2.6),
    )
    for value, height in ((1.0, 3.0), (2.0, 4.3), (5.0, 7.3), (10.0, 11.9)):
        c.text(1.085, height - 0.25, f"$\\lambda = {value:g}$", fontsize=8, color=INK, va="center")
    panel_title(c, "(c) Where they end")
    fig.tight_layout(w_pad=1.2)
    save(fig, "sweep")


# ---------------------------------------------------------------- the N-player game


def quantile_rivals(N, centre, width):
    """N - 1 rivals spread like a realistic group: at the quantiles of N(centre, width^2)."""
    return centre + width * norm.ppf((np.arange(1, N) - 0.5) / (N - 1))


def rule_on_grid(solution, N, t, x, rivals):
    """My position at time t for each wealth in x, with the same rivals for every x."""
    y = np.broadcast_to(rivals, (len(x), N - 1)).copy()
    return solution.position(np.full(len(x), t), x, y)


def play_games(N, n_games=201, steps=400, seed=7):
    """n_games games of N investors who all follow the trained rule, each from their own seat
    (the Euler steps of the repo's Monte Carlo). Returns every path: (steps + 1, games, N)."""
    p = params()
    solution = league_solution(N)
    rng = np.random.default_rng(seed)
    dt = p.T / steps
    X = rng.normal(p.m0_mean, p.m0_std, (n_games, N))
    path = [X]
    for k in range(steps):
        own, others = seats(X)
        pi = solution.position(k * dt, own.ravel(), others.reshape(-1, N - 1)).reshape(n_games, N)
        pi = np.clip(pi, 0.0, 10.0)
        X = (
            X
            + (p.r * X + pi * (p.mu - p.r)) * dt
            + p.sigma * pi * np.sqrt(dt) * rng.standard_normal((n_games, N))
        )
        path.append(X)
    return np.array(path)


def fig_league_game():
    """One game for N = 2, 5 and 20: every investor's wealth and the group's average, on top of
    the group's average in 40 other games (how much the bar depends on luck)."""
    p = params()
    fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 2.45), sharey=True)
    for ax, N in zip(axes, (2, 5, 20), strict=True):
        path = play_games(N)
        t = np.linspace(0, p.T, len(path))
        average = path.mean(axis=2)  # (steps + 1, games)
        shown = int(np.argsort(average[-1])[len(average[-1]) // 2])  # the game with median luck
        ax.plot(t, average[:, :40], color="#c9c9c9", lw=0.5)
        ax.plot(t, path[:, shown, :], color=PINN, lw=0.7, alpha=0.85)
        ax.plot(t, average[:, shown], color=INK, lw=1.6)
        ax.set(xlabel="time $t$", xlim=(0, 1), ylim=(0.35, 2.05))
        panel_title(ax, f"$N = {N}$")
    axes[0].set_ylabel("wealth")
    label(
        axes[0],
        "the two investors\nof one game",
        (0.62, float(path_point(2, 0.62))),
        (0.3, 1.72),
        ha="center",
    )
    label(axes[1], "their average:\nthe bar", (0.8, 1.06), (0.7, 0.55), ha="center")
    label(axes[2], "the bar in 40\nother games", (0.93, 1.03), (0.62, 0.52), ha="center")
    fig.tight_layout(w_pad=1.0)
    save(fig, "league_game")


def path_point(N, t):
    """Wealth of the richer investor of the median-luck game at time t (to anchor a label)."""
    path = cached(("games", N), lambda: play_games(N))
    average = path.mean(axis=2)
    shown = int(np.argsort(average[-1])[len(average[-1]) // 2])
    return path[int(t * (len(path) - 1)), shown].max()


ME, RIVAL = "#a12f9a", "#0f7a55"  # me and my rivals, as in the class slides (validated pair)


def league_step_miniature(p, N, s, rng):
    """One training step in miniature: six situations instead of 6000, one column of N wealths
    each (mine first), in the proportions of sample_batch: two groups (A), two with someone far
    (B: me, then a rival), one next to the kink and one at the end of the year. Built from the
    repo's _group; the far and kink draws follow sample_batch, with who is far fixed for show."""

    def group_at(t):
        return _group(rng, np.array([[t]]), N, p, s)[0]

    cols = []
    for _ in range(2):
        t = rng.uniform(0.0, p.T)
        cols.append({"kind": "A", "t": t, "w": group_at(t), "far": None})
    for who in (0, int(rng.integers(1, N))):
        t = rng.uniform(0.0, p.T)
        w = group_at(t)
        w[who] = rng.uniform(*s.far)
        cols.append({"kind": "B", "t": t, "w": w, "far": who})
    t = rng.uniform(p.T - s.kink_dt, p.T)
    w = group_at(t)
    w[0] = w[1:].mean() + rng.uniform(-s.kink_dx, s.kink_dx)
    cols.append({"kind": "kink", "t": t, "w": w, "far": None})
    cols.append({"kind": "final", "t": p.T, "w": group_at(p.T), "far": None})
    for pair in (slice(0, 2), slice(2, 4)):  # each pair in time order, as on the slide
        cols[pair] = sorted(cols[pair], key=lambda c: c["t"])
    return cols


def fig_league_points():
    """The training situations of the N-player network, as on the class slides (N = 5).
    (a) One step in miniature: six situations, one column of five wealths each, by type.
    (b) 900 situations drawn by the repo's own sample_batch in the real proportions, on the
    time-wealth plane, over the band of the population without the penalty."""
    p = params()
    s = PointSettings()
    N = 5
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.3), sharey=True, gridspec_kw={"width_ratios": [1, 1.5]}
    )

    # (a) the miniature step: each situation is a column, mine purple, my rivals green
    cols = league_step_miniature(p, N, s, np.random.default_rng(516))
    spots = [0.0, 1.0, 2.4, 3.4, 4.8, 6.2]
    for x0, c in zip(spots, cols, strict=True):
        w = c["w"]
        a.plot([x0, x0], [w.min(), w.max()], color=MUTED, lw=0.8, alpha=0.6, zorder=1)
        a.plot(np.full(N - 1, x0), w[1:], "o", ms=4.6, color=RIVAL, mec="white", mew=0.6, zorder=2)
        a.plot(x0, w[0], "o", ms=5.6, color=ME, mec="white", mew=0.6, zorder=3)
        if c["far"] is not None:
            a.plot(
                x0,
                w[c["far"]],
                "o",
                ms=10.5,
                mfc="none",
                mec=ME if c["far"] == 0 else RIVAL,
                mew=1.1,
                zorder=3,
            )
        if c["kind"] == "kink":
            a.plot(
                [x0 - 0.42, x0 + 0.42],
                [w[1:].mean()] * 2,
                color=RIVAL,
                lw=1.1,
                ls=(0, (2.5, 1.5)),
                zorder=1,
            )
            a.text(x0 + 0.5, w[1:].mean(), "$\\bar y$", fontsize=8, color=RIVAL, va="center")
    # under each column its time; under each pair its type
    a.set_xticks(spots, ["$T$" if c["kind"] == "final" else f"{c['t']:.2f}" for c in cols])
    a.tick_params(axis="x", length=0, labelsize=7.5, labelcolor=MUTED)
    for xc, name in zip(
        [0.5, 2.9, 4.8, 6.2], ["A: groups", "B: far", "kink", "final"], strict=True
    ):
        a.text(
            xc, -0.16, name, transform=a.get_xaxis_transform(), ha="center", va="top", fontsize=8.5
        )
    a.set(xlim=(-0.6, 6.9), ylim=(-1.7, 3.7), ylabel="wealth")
    a.set_yticks([-1, 0, 1, 2, 3])
    a.grid(axis="x", visible=False)
    panel_title(a, "(a) One step, in miniature")

    # (b) many situations from the training code itself, mine on top of my rivals'
    small = s.scaled(0.15)  # 300 + 300 + 150 + 150 = 900 situations, the real proportions
    batch = league_batch(
        p,
        N,
        small,
        np.random.default_rng(7),
        torch.device("cpu"),
        ShortfallTerminal(p, N),
        MertonRivals(p),
    )
    t = np.concatenate([batch["t"].numpy(), batch["t_T"].numpy()]).ravel()
    x = np.concatenate([batch["x"].numpy(), batch["x_T"].numpy()]).ravel()
    y = np.concatenate([batch["y"].numpy(), batch["y_T"].numpy()])
    tt = np.linspace(0.0, p.T, 101)
    M, S = population_mean(tt, p), np.sqrt(population_var(tt, p))
    b.fill_between(tt, M - 2 * S, M + 2 * S, color="#e9e9e9", lw=0, zorder=0)
    b.plot(np.repeat(t, N - 1), y.ravel(), "o", ms=1.7, color=RIVAL, alpha=0.55, mew=0, zorder=1)
    b.plot(t, x, "o", ms=1.9, color=ME, alpha=0.8, mew=0, zorder=2)
    b.set(xlabel="time $t$", xlim=(-0.02, 1.04))
    b.set_xticks([0, 0.25, 0.5, 0.75, 1.0], ["0", "0.25", "0.5", "0.75", "$T = 1$"])
    backed = dict(
        facecolor="white", edgecolor="none", alpha=0.85, pad=1.2
    )  # readable over the dots
    for text, xy, xytext in (
        ("the population without the penalty,\nmean $\\pm$ 2 sd", (0.3, 0.62), (0.3, -1.3)),
        ("kink and final:\nnear and at $T$", (0.95, 2.05), (0.72, 3.15)),
    ):
        b.annotate(
            text,
            xy=xy,
            xytext=xytext,
            fontsize=8,
            color=INK,
            ha="center",
            va="center",
            bbox=backed,
            arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.6, shrinkA=1, shrinkB=2),
        )
    b.plot([], [], "o", ms=4.5, color=ME, label="me")
    b.plot([], [], "o", ms=4.5, color=RIVAL, label="my rivals ($N = 5$)")
    b.legend(
        loc="lower right",
        bbox_to_anchor=(1.0, 0.985),
        ncol=2,
        handletextpad=0.1,
        columnspacing=1.0,
        borderaxespad=0,
    )
    panel_title(b, "(b) Where the situations land")
    fig.tight_layout(w_pad=1.0)
    save(fig, "league_points")


def fig_league_rounds():
    """(a) How much the rule changes from one round to the next, for every N. (b) The rule after
    each round for N = 5 (start of the year, rivals spread like the population)."""
    p = params()
    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.3))
    for N in LEAGUE_N:
        status = json.loads(
            (LEAGUE / f"N{N:02d}_seed0" / "status.json").read_text(encoding="utf-8")
        )
        deltas = status["deltas"]
        a.plot(
            range(1, len(deltas) + 1),
            deltas,
            color=N_COLOR[N],
            lw=1.4,
            marker="o",
            ms=3.2,
            label=f"$N = {N}$",
        )
    a.axhline(0.02, color=MUTED, lw=0.8, ls=":")
    a.text(5.05, 0.0235, "accepted below 0.02", fontsize=8, color=MUTED, va="bottom", ha="right")
    a.set_yscale("log")
    a.set(xlabel="round", ylabel="change of the rule, $\\Delta_k$", ylim=(0.0015, 1.0))
    a.set_xticks([1, 2, 3, 4, 5])
    a.legend(loc="upper right", ncol=2, columnspacing=1.0, handlelength=1.6)
    panel_title(a, "(a) The rule settles in a few rounds")

    N = 5
    x = np.linspace(0.0, 2.2, 221)
    rivals = quantile_rivals(N, p.m0_mean, p.m0_std)
    b.axhline(merton_pi(0.0, p), color=REF, lw=1.2, ls=":")
    greys = ["#c2c2c2", "#8f8f8f", "#5c5c5c", INK]
    for k, grey in zip(range(1, 5), greys, strict=True):
        solution = load_solution(LEAGUE / f"N{N:02d}_seed0" / f"round_{k:02d}.pt", pick_device())
        b.plot(x, rule_on_grid(solution, N, 0.0, x, rivals), color=grey, lw=1.5)
    b.set(xlabel="my wealth $x$", ylabel="dollars in the stock", xlim=(0, 2.2), ylim=(0, 1.9))
    label(
        b,
        "rivals' position in round 1\n(no penalty)",
        (0.3, merton_pi(0.0, p)),
        (0.62, 1.75),
        ha="center",
    )
    label(b, "after round 1", (1.22, 1.0), (1.72, 0.62), ha="center")
    label(b, "after rounds 2, 3 and 4", (1.0, 0.72), (0.52, 0.28), ha="center")
    panel_title(b, "(b) My rule after each round, $N = 5$")
    fig.tight_layout(w_pad=2.0)
    save(fig, "league_rounds")


def fig_league_rule():
    """(a) My rule at the start of the year for every group size, with the rivals spread like the
    population. (b) For N = 5 at mid-year, my rule against my wealth and my rivals' mean."""
    p = params()
    x = np.linspace(0.0, 2.2, 221)
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(WIDTH, 2.5), gridspec_kw={"width_ratios": [1.0, 1.08]}
    )
    a.axhline(merton_pi(0.0, p), color=REF, lw=1.2, ls=":")
    for N in LEAGUE_N:
        rivals = quantile_rivals(N, p.m0_mean, p.m0_std)
        a.plot(
            x,
            rule_on_grid(league_solution(N), N, 0.0, x, rivals),
            color=N_COLOR[N],
            lw=1.5,
            label=f"$N = {N}$",
        )
    a.plot(x, fd_equilibrium().hjb.position(0.0, x), color=FD, ls=DASH, lw=1.4, label="mean field")
    a.axvline(p.m0_mean, color=MUTED, lw=0.7, ls=":")
    a.set(xlabel="my wealth $x$", ylabel="dollars in the stock", xlim=(0, 2.2), ylim=(0, 1.9))
    a.legend(loc="lower right", handlelength=1.8, borderaxespad=0.1)
    a.text(1.03, 1.8, "my rivals' average", fontsize=8, color=MUTED)
    panel_title(a, "(a) Smaller groups, smaller dip")

    N, t = 5, 0.5
    mean, width = population_mean(t, p), np.sqrt(population_var(t, p))
    xs, bars = np.linspace(0.3, 1.9, 161), np.linspace(mean - 0.3, mean + 0.3, 61)
    grid = np.array(
        [rule_on_grid(league_solution(N), N, t, xs, quantile_rivals(N, c, width)) for c in bars]
    )
    mesh = b.pcolormesh(
        xs,
        bars,
        grid,
        cmap=BLUES.reversed(),
        vmin=0.4,
        vmax=1.7,
        shading="gouraud",
        rasterized=True,
    )
    b.plot(bars, bars, color=INK, lw=1.0, ls=":")
    b.set(
        xlabel="my wealth $x$",
        ylabel="my rivals' average $\\bar y$",
        xlim=(0.3, 1.9),
        ylim=(bars[0], bars[-1]),
    )
    b.grid(False)
    b.text(1.0, 0.9, "$x = \\bar y$", fontsize=8, color=INK, rotation=60)
    bar = fig.colorbar(mesh, ax=b, pad=0.02, aspect=28)
    bar.set_label("dollars in the stock", fontsize=8)
    bar.outline.set_visible(False)
    bar.ax.tick_params(labelsize=7, length=2)
    panel_title(b, "(b) The dip follows my rivals, $N = 5$")
    fig.tight_layout(w_pad=1.6)
    save(fig, "league_rule")


def fig_league_group():
    """(a) The group's average final wealth for every N (Monte Carlo of the trained rules) against
    the mean-field game at the reduced penalty. (b) What ignoring the rivals costs one investor."""
    table = {row["N"]: row for row in league_json("table")}
    refs = league_json("references")
    spots = np.arange(len(LEAGUE_N) + 1)
    names = [str(N) for N in LEAGUE_N] + ["$\\infty$"]

    fig, (a, b) = plt.subplots(1, 2, figsize=(WIDTH, 2.35))
    reduced = [refs["lam_N"][str(N)]["mbar"] for N in LEAGUE_N] + [refs["lam"]["mbar"]]
    a.plot(
        spots,
        reduced,
        color=FD,
        ls=DASH,
        lw=1.4,
        marker="o",
        ms=2.8,
        label="mean field at $\\lambda_N$",
    )
    a.errorbar(
        spots[:-1],
        [table[N]["mean"] for N in LEAGUE_N],
        yerr=[2 * table[N]["mean_stderr"] for N in LEAGUE_N],
        fmt="o",
        ms=4.5,
        color=PINN,
        elinewidth=1.0,
        capsize=2,
        label="$N$-player game (PINN)",
        zorder=3,
    )
    a.set(xlabel="investors in the group, $N$", ylabel="average final wealth", ylim=(1.062, 1.090))
    a.set_xticks(spots, names)
    a.legend(loc="upper right", handlelength=2.2)
    panel_title(a, "(a) The group's average")

    costs = league_costs()
    for name, color in (("merton", REF), ("mean_field", FD)):
        mean, error = np.array([costs[str(N)][name] for N in LEAGUE_N]).T
        b.errorbar(
            spots[:-1],
            mean,
            yerr=2 * error,
            color=color,
            lw=1.5,
            marker="o",
            ms=3.2,
            elinewidth=0.9,
            capsize=2,
        )
    merton, field = (
        [costs[str(N)][name][0] for N in LEAGUE_N] for name in ("merton", "mean_field")
    )
    b.set(xlabel="investors in the group, $N$", ylabel="utility lost (%)", ylim=(0, 6.6))
    b.set_xticks(spots[:-1], names[:-1])
    label(b, "playing as if there\nwere no penalty", (3, merton[3]), (1.5, 4.9), ha="center")
    label(b, "using the mean-field rule", (2, field[2]), (2.6, 1.4), ha="center")
    panel_title(b, "(b) The cost of ignoring the rivals")
    fig.tight_layout(w_pad=2.0)
    save(fig, "league_group")


FIGURES = {
    "facts": facts,
    "utility": fig_utility,
    "points": fig_points,
    "phi_map": fig_phi_map,
    "strategy": fig_strategy,
    "crowd": fig_crowd,
    "sweep": fig_sweep,
    "league_game": fig_league_game,
    "league_points": fig_league_points,
    "league_rounds": fig_league_rounds,
    "league_rule": fig_league_rule,
    "league_group": fig_league_group,
}


def main():
    set_style()
    for name in sys.argv[1:] or FIGURES:
        FIGURES[name]()


if __name__ == "__main__":
    main()
