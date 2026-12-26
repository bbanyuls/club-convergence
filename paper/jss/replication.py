"""Replicates the results of the manuscript.

    pip install "convergence-clubs[plot]==0.2.0"
    python replication.py

It prints the tables the manuscript quotes, writes the four figures to figures/, and stops
with an AssertionError if a number differs from the published one. It takes a few seconds.
The bootstrap uses a fixed seed. mendez2020_stata.csv has to be next to this file, or in
tests/fixtures of the repository. The timings of the manuscript depend on the computer and
come from benchmark_jobs.py.
"""

import platform
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

import convergence_clubs as cc  # noqa: E402

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
FIXTURE = HERE / "mendez2020_stata.csv"
if not FIXTURE.exists():
    FIXTURE = HERE.parents[1] / "tests" / "fixtures" / "mendez2020_stata.csv"


# The figures are drawn at the width of the page, so the text has its real size.
WIDTH = 6.0
INK, SOFT, GRID, ACCENT = "#1a1a1a", "#6b6b6b", "#e4e4e4", "#1f5fae"
UNITS, SHADES = "#c4c4c4", ["#b9d0ea", "#6b9bd1", ACCENT]
STYLE = {
    "font.family": "STIXGeneral",
    "mathtext.fontset": "stix",
    "font.size": 9,
    "axes.labelsize": 9,
    "axes.labelcolor": SOFT,
    "axes.edgecolor": "#b0b0b0",
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.spines.left": False,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "xtick.labelcolor": SOFT,
    "ytick.labelcolor": SOFT,
    "xtick.color": "#b0b0b0",
    "xtick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.size": 0,
    "pdf.fonttype": 42,
}


def heading(ax, name, detail=""):
    """The name of a panel in black, with a detail after it in grey."""
    title = ax.annotate(
        name, (0, 1), (0, 6), xycoords="axes fraction", textcoords="offset points", color=INK
    )
    if detail:
        width = title.get_window_extent().width * 72 / ax.figure.dpi
        ax.annotate(
            detail, (0, 1), (width + 5, 6), xycoords="axes fraction",
            textcoords="offset points", color=SOFT,
        )  # fmt: skip


def year_panels(ylabel):
    """Two rows of three panels that share both axes."""
    fig, axes = plt.subplots(
        2, 3, figsize=(WIDTH, 3.7), sharex=True, sharey=True, layout="constrained"
    )
    fig.get_layout_engine().set(w_pad=0.08, h_pad=0.08)
    fig.supylabel(ylabel, fontsize=9, color=SOFT)
    for ax in axes.flat:
        ax.set_xticks([1970, 1980, 1990, 2000])
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
    return fig, axes.flat


def draw_paths(data, merged):
    fig, axes = year_panels("Relative transition path")
    paths = data / data.mean(axis=0)
    years = [int(year) for year in data.columns]
    for number, (ax, club) in enumerate(zip(axes, merged, strict=True), 1):
        part = paths.loc[merged.units(club.name)]
        ax.plot(years, part.T, color=UNITS, linewidth=0.5)
        ax.plot(years, part.mean(), color=ACCENT, linewidth=2)
        heading(ax, f"Club {number}", f"{len(part)} countries")
    return fig


def draw_sigma(sigma):
    fig, axes = year_panels("Dispersion (1970 = 1)")
    series = sigma.series / sigma.series.iloc[0]
    years = [int(year) for year in series.index]
    for number, (ax, group) in enumerate(zip(axes, series, strict=True)):
        ax.plot(years, series.drop(columns=group), color=UNITS, linewidth=0.6)
        ax.axhline(1, color="#9a9a9a", linewidth=0.6)
        ax.plot(years, series[group], color=ACCENT, linewidth=2)
        change = f"{series[group].iloc[-1] - 1:+.0%}".replace("-", "\N{MINUS SIGN}")
        heading(ax, f"Club {number}" if number else "All countries", change)
    return fig


def draw_dynamics(dynamics):
    fig, (left, right) = plt.subplots(1, 2, figsize=(WIDTH, 2.9), layout="constrained")
    fig.get_layout_engine().set(w_pad=0.08)
    matrix, labels = dynamics.matrix.to_numpy(), list(dynamics.labels)
    ramp = matplotlib.colors.LinearSegmentedColormap.from_list("blue", ["#f4f7fb", ACCENT])
    left.imshow(matrix, cmap=ramp, vmin=0, vmax=1, aspect="auto")
    for i, row in enumerate(matrix):
        for j, share in enumerate(row):
            if share >= 0.005:
                color = "white" if share > 0.5 else INK
                left.text(j, i, f"{share:.2f}", ha="center", va="center", color=color)
    left.set_xticks(np.arange(4) + 0.5, minor=True)
    left.set_yticks(np.arange(4) + 0.5, minor=True)
    left.grid(which="minor", color="white", linewidth=2)
    left.tick_params(which="both", length=0)
    left.spines[:].set_visible(False)
    left.set_xticks(range(5), labels, fontsize=7)
    left.set_yticks(range(5), labels, fontsize=7)
    left.set_xlabel("Relative income five years later")
    left.set_ylabel("Relative income")
    heading(left, "Transition probabilities")

    shares = dynamics.distributions()
    for i, (name, color) in enumerate(zip(shares, SHADES, strict=True)):
        right.bar(
            np.arange(5) + (i - 1) * 0.27, shares[name], 0.24, color=color, label=name.capitalize()
        )
    right.set_xticks(range(5), labels, fontsize=7)
    right.tick_params(axis="x", length=0)
    right.set_yticks([0, 0.1, 0.2, 0.3], ["0%", "10%", "20%", "30%"])
    right.set_ylim(0, 0.4)
    right.grid(axis="y", color=GRID, linewidth=0.6)
    right.set_axisbelow(True)
    right.set_xlabel("Relative income")
    right.legend(
        ncols=3, frameon=False, loc="upper left", borderaxespad=0, borderpad=0, handlelength=0.9,
        handleheight=0.9, handletextpad=0.4, columnspacing=1.2, fontsize=8.5, labelcolor=SOFT,
    )  # fmt: skip
    heading(right, "Share of countries")
    return fig


def draw_stability(boot, threshold=0.8):
    fig, ax = plt.subplots(figsize=(WIDTH, 3.4), layout="constrained")
    table = boot.stability()
    clubs = [club.name for club in boot.baseline.clubs]
    for row, club in enumerate(clubs):
        part = table.loc[table["baseline_club"] == club, "stability"].sort_values()
        # Countries with almost the same share are stacked around the row of their club, in
        # steps that start at the threshold, so that no dot changes side.
        step = np.floor((part - threshold) / 0.0125 + 1e-9)
        near = (threshold + (step + 0.5) * 0.0125).clip(upper=1)
        place = near.groupby(near).cumcount()
        size = near.groupby(near).transform("size")
        height = row + (place - (size - 1) / 2) * min(0.13, 0.8 / size.max())
        below = part < threshold
        ax.scatter(near, height, s=13, color=np.where(below, ACCENT, UNITS), linewidths=0)
        ax.text(1.03, row, f"{below.sum()} of {len(part)}", va="center", color=SOFT)
        if below.any():
            ax.annotate(
                part.index[0], (near.iloc[0], row), (-6, 0), textcoords="offset points",
                ha="right", va="center", fontsize=8.5, color=SOFT,
            )  # fmt: skip
    ax.axvline(threshold, color="#9a9a9a", linewidth=0.6, zorder=0)
    ax.text(1.03, -0.75, "Below 0.8", va="center", color=SOFT)
    ax.set_yticks(range(len(clubs)), [f"Club {n}" for n in range(1, len(clubs) + 1)])
    ax.tick_params(axis="y", labelcolor=INK, labelsize=9)
    ax.set_ylim(len(clubs) - 0.4, -0.95)
    ax.set_xlim(0.35, 1.015)
    ax.set_xticks([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0])
    ax.set_xlabel("Share of resamples with the same club mates")
    return fig


def figure(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, metadata={"CreationDate": None})
    plt.close(fig)
    print(f"wrote figures/{name}")


def section(title):
    print(f"\n{'=' * 8} {title}")


def r_journal():
    """Sichera and Pizzuto (2019), The R Journal 11(2): clubs of the GDP panel."""
    section("1. GDP panel: the R package's published example")
    data = cc.load_filtered_gdp()
    model = cc.log_t_test(cc.cross_sectional_variation(data.to_numpy()), time_trim=1 / 3)
    print(model)
    assert (round(model.beta, 3), round(model.std_err, 3), round(model.t_value, 3)) == (
        -0.875,
        0.005,
        -159.555,
    )
    clubs = cc.find_clubs(data)
    print(clubs.summary())
    # The code in the manuscript starts from the raw data and gives the same clubs.
    from_raw = cc.find_clubs(cc.hp_filter(np.log(cc.load_gdp()), lamb=400))
    print(from_raw.summary())
    assert from_raw.memberships().equals(clubs.memberships())
    assert clubs.summary()["n_units"].tolist() == [50, 30, 21, 24, 14, 11, 2]
    merged = clubs.merge("PS")
    print(merged.summary())
    print(merged.memberships().head(3))
    assert [len(club) for club in merged] == [50, 30, 21, 38, 11, 2]
    figure(draw_paths(data, merged), "transition_paths.pdf")
    return data


def _labels(result):
    return [None if c == "divergent" else int(c[4:]) for c in result.memberships()]


def _stata(column):
    return [None if pd.isna(v) else int(v) for v in column]


def stata():
    """Mendez (2020): the eight psecta/imergeclub classifications."""
    section("2. Eight published Stata classifications (Mendez, 2020)")
    mendez = pd.read_csv(FIXTURE)
    rows = []
    others = {"R": [], "R up to 2.2.5": []}
    for sample in ["hiYes", "hiNo"]:
        for variable in ["log_lp", "log_ky", "log_h", "log_tfp"]:
            part = mendez[mendez["sample"] == sample]
            wide = cc.wide_panel(part, unit="country", time="year", value=variable)
            last = part[part["year"] == part["year"].max()].set_index("country").reindex(wide.index)
            clubs = cc.find_clubs(wide, convention="Stata", time_trim=0.333)

            same_initial = _labels(clubs) == _stata(last[f"club_{variable}"])
            same_final = _labels(clubs.merge("PS")) == _stata(last[f"finalclub_{variable}"])
            rows.append((sample, variable, len(wide), same_initial, same_final))
            for name, options in [("R", {}), ("R up to 2.2.5", {"core_rule": "max_abs_t"})]:
                other = cc.find_clubs(wide, time_trim=1 / 3, **options)
                if _labels(other) != _stata(last[f"club_{variable}"]):
                    others[name].append(f"{sample}/{variable}")
    table = pd.DataFrame(rows, columns=["sample", "variable", "units", "clubs", "merged"])
    print(table.to_string(index=False))
    assert table[["clubs", "merged"]].all().all()
    print("classifications that differ under the R conventions:", others)
    assert others["R"] == ["hiYes/log_tfp"]
    assert others["R up to 2.2.5"] == ["hiYes/log_tfp", "hiNo/log_h"]


def robustness(data):
    section("3. Sensitivity to the settings")
    runs = cc.sensitivity(
        data, time_trim=[1 / 3, 0.25, 0.3, 0.4], hac_method=["FQSB", "AQSB"], merge=[None, "PS"]
    )
    table = runs.table()
    print(table.head(8).to_string())
    print(f"{len(table)} runs; clubs found: {sorted(int(n) for n in table['n_clubs'].unique())}")
    stability = runs.stability()
    print(stability.describe().round(3))
    assert len(table) == 16
    assert (table["n_clubs"].min(), table["n_clubs"].max()) == (4, 9)
    share = stability["stability"]
    assert (round(share.median(), 2), round(share.min(), 2)) == (0.84, 0.41)

    section("4. Bootstrap confidence in each membership")
    boot = cc.bootstrap(data, 200, merge="PS", seed=0)
    figure(draw_stability(boot), "bootstrap_stability.pdf")
    uncertain = boot.uncertain(0.8)
    print(f"{len(uncertain)} of {data.shape[0]} units below 80% confidence")
    print(uncertain.head(10))
    assert (len(uncertain), data.shape[0]) == (52, 152)


def classical(data):
    section("5. Classical measures on the same clubs")
    gdp = cc.load_gdp()
    merged = cc.find_clubs(data).merge("PS")

    absolute = cc.beta_convergence(gdp)
    conditional = cc.beta_convergence(gdp, clubs=merged, club_effects=True)
    print(f"absolute beta {absolute.beta:.4f} (p = {absolute.p_value:.2f})")
    print(
        f"conditional beta {conditional.beta:.4f} (t = {conditional.t_value:.1f}), "
        f"half-life {conditional.half_life:.0f} years"
    )
    assert (round(absolute.beta, 4), round(conditional.beta, 4)) == (-0.0004, -0.0151)
    assert round(absolute.p_value, 2) == 0.81
    assert round(conditional.t_value, 1) == -14.8
    assert round(conditional.half_life) == 33

    sigma = cc.sigma_convergence(gdp, clubs=merged)
    figure(draw_sigma(sigma), "sigma.pdf")
    trend = sigma.trend()
    rise = trend.loc["all units", "last"] / trend.loc["all units", "first"] - 1
    converging = trend["converging"].tolist()
    print(f"dispersion of all countries: {rise:+.0%}; clubs converging: {converging}")
    assert round(rise, 2) == 0.16
    assert trend["converging"].tolist() == [False] + [True] * 5

    dynamics = cc.distribution_dynamics(gdp, lag=5, clubs=merged)
    figure(draw_dynamics(dynamics), "dynamics.pdf")
    ergodic = dynamics.distributions()["ergodic"]
    print(ergodic.round(3).to_string())
    assert [round(ergodic.iloc[0], 2), round(ergodic.iloc[2], 2), round(ergodic.iloc[-1], 2)] == [
        0.28,
        0.12,
        0.32,
    ]

    pairwise = cc.pairwise_convergence(gdp, clubs=merged).summary()
    print(pairwise.round(3))
    assert pairwise["n_pairs"].tolist() == [11476, 2629, 8847]
    assert pairwise["share_rejected"].round(3).tolist() == [0.128, 0.159, 0.118]


def main():
    warnings.simplefilter("ignore", cc.ClubConvergenceWarning)
    print(
        f"Python {platform.python_version()}, NumPy {np.__version__}, pandas {pd.__version__}, "
        f"matplotlib {matplotlib.__version__}, convergence-clubs {cc.__version__}"
    )
    plt.rcParams.update(STYLE)
    data = r_journal()
    stata()
    robustness(data)
    classical(data)
    section("done: every check passed")


if __name__ == "__main__":
    main()
