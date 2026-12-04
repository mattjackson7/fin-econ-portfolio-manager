# Dashboard

The Streamlit front end. Run it from the repo root with `streamlit run app/Home.py`.

The dashboard draws nothing it has not been given. Until the models are connected, every
figure, chart and table shows an empty state saying what will appear there.

## Layout

| Folder | What it holds |
| --- | --- |
| `Home.py` | Entry point: page settings, theme, navigation. No page content. |
| `views/` | One file per page: `home`, `assistant`, `portfolio`, `optimize`, `research`, `trade`, `goals`, `settings`. |
| `services/` | Data handling. `contracts.py` defines every figure the pages draw; `source.py` is where pages get them; `model_source.py` computes them from `models/`; `profile.py` keeps the client's answers; `assistant.py` runs the chat. |
| `ui/` | Presentation. `tokens.py` (colours, fonts), `styles.css`, `components.py` (every visual pattern), `charts.py` (Plotly figures), `format.py` (how numbers are written), `shell.py` (pages and sidebar). |
| `static/` | Self-hosted fonts (Newsreader, Jost; OFL licence alongside) and the sidebar artwork. |

Calculations stay in `models/`. Pages only call `services/` and `ui/`.

## Connecting the models

The models are connected: `services/model_source.py` implements every `PortfolioSource` method
by calling `models/` and reading the saved tables in `report/results/`, and `get_source()` returns
it whenever the data files exist (otherwise `NotConnected`, so every page shows its empty state).

- Client figures need a complete intake; until then pages show their empty states.
- The account is a demo (`models/account.py`): the client's money run by the manager since the
  start of 2024, a real backtest scaled so today's value is the amount they entered.
- Each client's figures are computed once per set of answers (about 8 seconds, then cached).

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

`python3 -m pytest tests/test_app.py` renders every page and checks that Settings writes to the intake. `tests/test_app_connected.py` renders every page with a complete client, and `tests/test_assistant.py` tests the chat's tools with a stand-in for OpenAI.
