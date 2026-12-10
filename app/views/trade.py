"""Trade: review the changes the manager proposes. Nothing is executed from the dashboard."""
from services.contracts import turnover
from services.source import get_source
from ui import components as ui
from ui import format as fmt

source = get_source()
trades = source.proposed_trades()

ui.page_header("Trade", "Nothing is executed from here.")

ui.stats([
    ui.Stat("Trades", str(len(trades)) if trades else None),
    ui.Stat("Turnover", fmt.pct(turnover(trades)) if trades else None, note="Share of portfolio traded"),
    ui.Stat("Largest change", fmt.pct(max((t.change for t in trades), key=abs), signed=True) if trades else None),
])

ui.gap(28)
# One shared reason (the usual case: a scheduled rebalance) is said once, not repeated on every row.
reasons = {t.reason for t in trades}
shared = len(reasons) == 1
ui.label("Proposed changes", next(iter(reasons)) if shared else None)
columns, widths = ["Fund", "Name", "Current", "Target", "Change"], [0.8, 2.0, 0.7, 0.7, 0.7]
ui.fund_rows(
    columns + ([] if shared else ["Reason"]),
    [(t.ticker, [t.name, fmt.pct(t.current_weight), fmt.pct(t.target_weight), fmt.pct(t.change, signed=True)]
      + ([] if shared else [t.reason])) for t in trades],
    key="trades", detail=source.fund_detail, numeric={2, 3, 4}, widths=widths + ([] if shared else [2.0]),
    empty="No changes proposed: holdings are close to target.",
)
