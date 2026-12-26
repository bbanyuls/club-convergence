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


def figure(fig, name):
    FIGURES.mkdir(exist_ok=True)
    fig.savefig(FIGURES / name, bbox_inches="tight")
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
    figure(merged.plot(ncols=3), "transition_paths.pdf")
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
    figure(boot.plot_stability().figure, "bootstrap_stability.pdf")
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
    figure(sigma.plot(index=True).figure, "sigma.pdf")
    trend = sigma.trend()
    rise = trend.loc["all units", "last"] / trend.loc["all units", "first"] - 1
    converging = trend["converging"].tolist()
    print(f"dispersion of all countries: {rise:+.0%}; clubs converging: {converging}")
    assert round(rise, 2) == 0.16
    assert trend["converging"].tolist() == [False] + [True] * 5

    dynamics = cc.distribution_dynamics(gdp, lag=5, clubs=merged)
    figure(dynamics.plot(), "dynamics.pdf")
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
    data = r_journal()
    stata()
    robustness(data)
    classical(data)
    section("done: every check passed")


if __name__ == "__main__":
    main()
