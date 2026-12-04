"""Trade: review the changes the manager proposes. Nothing is executed from the dashboard."""
from services.contracts import turnover
from services.source import get_source
from ui import components as ui
from ui import format as fmt

source = get_source()
trades = source.proposed_trades()

ui.page_header("Trade", "Review proposed changes before anything moves. Nothing is executed from here.")

ui.stats([
    ui.Stat("Trades", str(len(trades)) if trades else None),
    ui.Stat("Turnover", fmt.pct(turnover(trades)) if trades else None, note="Share of portfolio traded"),
    ui.Stat("Largest change", fmt.pct(max((t.change for t in trades), key=abs), signed=True) if trades else None),
])

ui.gap(28)
ui.label("Proposed changes")
ui.table(
    ["Fund", "Current", "Target", "Change", "Reason"],
    [[f"{t.ticker}  {t.name}", fmt.pct(t.current_weight), fmt.pct(t.target_weight),
      fmt.pct(t.change, signed=True), t.reason] for t in trades],
    numeric={1, 2, 3},
    empty="No changes proposed. Changes are proposed at each scheduled review, after a market shock, "
          "or when holdings drift from their targets.",
)
