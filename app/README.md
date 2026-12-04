# Dashboard

The Streamlit front end. Run it from the repo root with `streamlit run app/Home.py`.

The dashboard draws nothing it has not been given. Until the models are connected, every
figure, chart and table shows an empty state saying what will appear there.

## Layout

| Folder | What it holds |
| --- | --- |
| `Home.py` | Entry point: page settings, theme, navigation. No page content. |
| `views/` | One file per page: `home`, `portfolio`, `optimize`, `research`, `trade`, `goals`, `settings`. |
| `services/` | Data handling. `contracts.py` defines every figure the pages draw; `source.py` is where pages get them; `profile.py` keeps the client's answers. |
| `ui/` | Presentation. `tokens.py` (colours, fonts), `styles.css`, `components.py` (every visual pattern), `charts.py` (Plotly figures), `format.py` (how numbers are written), `shell.py` (pages and sidebar). |
| `static/` | Self-hosted fonts (Newsreader, Jost; OFL licence alongside) and the sidebar artwork. |

Calculations stay in `models/`. Pages only call `services/` and `ui/`.

## Connecting the models

1. Write a class in `services/` with the methods listed in `PortfolioSource` (`services/source.py`).
   Each returns a contract from `services/contracts.py`, or `None` when it has nothing.
2. Return it from `get_source()`. No page needs to change.

Read saved backtest results from `report/results/` rather than running backtests on a page.
Wrap slow loading in `st.cache_data`.

## Realized and expected

Contracts are either realized (what happened: `PerformanceHistory`, `Holding`, `RealizedStats`)
or expected (model estimates: `RiskReturn`, `EfficientFrontier`, `GrowthProjection`). The charts
keep them visually apart: realized history is a solid line; projections are dashed inside a
shaded range; estimate-based blocks are labelled "Expected".

## The client's answers

Settings and Goals save straight into an intake from `models/intake.py`, so validation and the
risk score are the model's. Answers last for the browser session. `services.profile.intake()`
returns the intake for `to_profile` → `profile_to_spec` → `build_portfolio`.

## Adding a page

1. Create `views/<name>.py` and build it from `ui.components`.
2. Add a `Destination` to `ui/shell.py`, and an icon to `ui/icons.py` under the same name.

## Checks

`python3 -m pytest tests/test_app.py` renders every page and checks that Settings writes to the intake.
