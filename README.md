<img src="assets/icon.svg" width="64" height="64" alt="">

# Club convergence

Are poorer countries catching up with richer ones? Often not all together, but in groups. This
Python package finds those groups, called **convergence clubs**, in any table of countries,
regions or companies over time.

[**See it in your browser**](https://clubs.bbanyuls.com) ·
[Documentation](https://bbanyuls.github.io/club-convergence/) ·
[Feature tour](docs/feature-tour.ipynb) ·
[Tutorial](docs/tutorial.ipynb)

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/bbanyuls/club-convergence/main/docs/transition_paths_dark.png">
  <img src="https://raw.githubusercontent.com/bbanyuls/club-convergence/main/docs/transition_paths.png" width="100%" alt="Paths of 152 countries from 1970 to 2003, one panel for each club">
</picture>

It uses the log t test and the clustering algorithm of Phillips and Sul (2007, 2009), and gives the
same results as the R package [ConvergenceClubs](https://github.com/rhobis/ConvergenceClubs)
(Sichera and Pizzuto, 2019), which it ports to Python.

## Try it

```bash
pip install "convergence-clubs[plot]"
```

```python
import numpy as np
import convergence_clubs as cc

gdp = cc.load_gdp()                         # GDP per person, 152 countries, 1970 to 2003
data = cc.hp_filter(np.log(gdp), lamb=400)  # logs, then the trend without business cycles

clubs = cc.find_clubs(data).merge("PS")     # find the clubs, then join those that belong together
clubs.summary()
#        n_units   beta  std_err  t_value  p_value  converges  merged_clubs
# club
# club1       50  0.382    0.041    9.282    1.000       True         club1
# club2       30  0.240    0.035    6.904    1.000       True         club2
# club3       21  0.110    0.032    3.402    1.000       True         club3
# club4       38 -0.044    0.070   -0.636    0.262       True  club4, club5
# club5       11  1.003    0.166    6.024    1.000       True         club6
# club6        2 -0.470    0.842   -0.559    0.288       True         club7

clubs.memberships()                         # the club of each country
clubs.plot()                                # the picture above
```

The 152 countries do not converge as a whole, but they do in six clubs. A club converges when its
`t_value` is above -1.65.

Then check how sure you can be, and share it:

```python
cc.bootstrap(data, 200, merge="PS", seed=0).uncertain(0.8)   # countries whose club is in doubt
cc.report(gdp, title="GDP clubs").save("report.html")        # everything, in one HTML file
```

## Why use it

- **You can trust the numbers.** On its reference cases it finds the same clubs as version 2.2.6 of
  the R package, with every statistic within 1e-8, and with
  `convention="Stata"` it matches Stata's `psecta` on all eight published classifications of
  Mendez (2020). See [how it is checked](docs/guide/validation.md).
- **It doubts its own clubs.** It tries other settings, measures how sure each membership is, and
  warns you when a club fails its own test.
- **It puts clubs in context.** β- and σ-convergence, distribution dynamics, Pesaran's pairwise test
  and an ordered logit of what explains the clubs.
- **It is light.** The core needs only numpy and pandas. Plots, interactive charts and maps are extras.

| On a map, hatched where uncertain | Pairs that converge, within and between clubs |
|---|---|
| ![Map of the clubs](docs/map.png) | ![Pairwise test](docs/pairwise.png) |

## What it does

| Task | Functions |
|---|---|
| Prepare the data | `wide_panel` (long → wide), `describe_missing`, `fill_gaps`, `balance`, `hp_filter`; two bundled panels: `load_gdp`, `load_productivity` |
| Test convergence | `log_t_test`, `cross_sectional_variation`, `relative_transition` |
| Find clubs | `find_clubs` (fixed or incremental `c*`, R or Stata `convention`), `.merge("PS" \| "vLT")`, `.merge_divergent()`, `.rename(...)` |
| Check them | `sensitivity` (grid of settings), `bootstrap` (units, business cycles or end of sample), `rolling_clubs` (clubs over time), `compare_clubs`, `adjusted_rand_index`; `n_jobs=-1` for large panels |
| Classical convergence | `beta_convergence`, `sigma_convergence`, `distribution_dynamics`, `pairwise_convergence` (ADF + KPSS) |
| Explain membership | `club_determinants` (ordered logit or probit), `spatial_clustering` (are clubs neighbours? join counts on a map) |
| Show the results | `.plot()` and 15 more plots, 4 themes (`light`, `dark`, `print`, `journal`) and your own, interactive charts, maps |
| Share them | `report` (self-contained HTML appendix), the `convergence-clubs` command line |

## Learn more

The documentation is at **<https://bbanyuls.github.io/club-convergence/>**, with the API reference.

| | |
|---|---|
| [**Feature tour**](docs/feature-tour.ipynb) | Every feature, with its output. The quickest way to see what the package does |
| [**Tutorial**](docs/tutorial.ipynb) | A complete analysis, explaining how to read each result |
| [The method](docs/guide/method.md) | The log t test, the clustering algorithm and merging, with the equations |
| [Choosing the settings](docs/guide/choosing-settings.md) | HP filter, `time_trim`, `c*`, HAC errors, merging, R or Stata, and how much each matters |
| [Finding clubs](docs/guide/clubs.md) | Bundled data, input and missing values, sorting, failing clubs, renaming, R and Stata conventions |
| [Robustness](docs/guide/robustness.md) | Sensitivity analysis, bootstrap confidence, clubs over time, large panels |
| [β, σ, dynamics, pairwise tests and determinants](docs/guide/classical.md) | The classical measures and the ordered logit of club membership |
| [Plots and maps](docs/guide/plots.md) | Every plot, themes and style, colours, interactive charts, maps, spatial clustering |
| [Report and command line](docs/guide/report-and-cli.md) | The HTML report ([example](docs/report-example.html)) and every CLI option |
| [Validation](docs/guide/validation.md) | Correspondence with the R API, tests against R and Stata, known differences |
| [References](docs/guide/references.md) | The papers behind each method |

Both notebooks are run by the test suite on every change, so their code always works.

## Versions and extras

Python 3.10 or later, with `numpy` (≥ 1.23) and `pandas` (≥ 1.5). The `plot` extra adds `matplotlib`
(≥ 3.7), `interactive` adds `plotly` (≥ 5.15) and `maps` adds `geopandas` (≥ 0.14.4). CI tests both
these oldest versions and the latest ones. In Jupyter, results display as tables.

## Development

```bash
uv sync                                  # create the environment
uv run pytest                            # run the tests (including both notebooks)
uv run ruff check . && uv run ruff format --check .
uv run mypy                              # static type checking
uv run pytest --cov                      # CI fails if coverage drops below 99%
Rscript scripts/generate_r_fixtures.R    # regenerate the R reference (needs R)
uv run python scripts/make_figures.py    # regenerate the figures in docs/
uv run python scripts/run_notebooks.py   # re-run the notebooks and save their outputs
```

CI runs the tests on Python 3.10–3.13 and on the oldest supported versions of the
dependencies; a weekly job checks the results against the current R package.

## How to cite

Please cite the software together with the methods you apply. `CITATION.cff` has the details;
GitHub's "Cite this repository" button and reference managers read it.

- the software: Banyuls, B. *convergence-clubs: club convergence analysis in Python*,
  <https://github.com/bbanyuls/club-convergence>;
- the method: Phillips and Sul (2007, 2009);
- the R package this ports, if you compare with it: Sichera and Pizzuto (2019);
- β/σ/dynamics, the Stata conventions or the bundled data: see the
  [references](docs/guide/references.md).

Changes are listed in [`CHANGELOG.md`](CHANGELOG.md).

## License

GPL-3.0-or-later. This package is a derivative of the R package ConvergenceClubs
(© Roberto Sichera and Pietro Pizzuto, GPL-3), and the bundled GDP datasets come from it.
The bundled productivity panel comes from the replication files of Mendez (2020) (MIT licence),
based on the Penn World Table 9.0 (Feenstra, Inklaar and Timmer, 2015; CC BY 4.0).
