# Demo cheat sheet · 5–7 min

## Pre-flight
- [ ] Restart: `pkill -f "streamlit run"; streamlit run app/Home.py` → **port 8501** only
- [ ] Assistant shows the mic (keys loaded)
- [ ] Warm-up: *Try an example* ×2 → Portfolio → My Profile → **Reset everything**
- [ ] Mic allowed · zoom 125% · other tabs closed · hotspot ready · Codespace timeout 240 min
- [ ] **Don't save any file during the demo** (it restarts the app)
- [ ] Start on **Assistant**, empty chat. Read-aloud on only if room audio works.

## Run of show

**1 · Assistant · mic · 75s**
> "Hi! I'm 35 and I've got about $150,000 to invest right now. I'm putting in around $15,000 a year until I retire at 65. I have two big goals: an $80,000 down payment on a house when I'm 40, and $5,000 a month in retirement income from 65 to 90. On risk, I could live with about a 30% drop in a bad year, I'd want roughly 90% in stocks, and I'd rate myself an 8 out of 10."

- **See:** 86% stocks · 2% bonds · 12% real assets
- **Say:** "GPT only listens and explains. It never picks funds."
- **Fails →** *Try an example* (bottom right)

**2 · "See how it was built" → Portfolio · 90s**
- Top: $150k invested Jan 2024 → **$218k** today
- Scroll to **Why this portfolio**:
  - Willingness **7.1** (three answers, averaged)
  - Goals **88%** funded → 6.8 from funding, but the money is ~36 yrs out → capacity **9.6**
  - Risk used = the lower = **7.1** → λ 2.16
  - 36-yr horizon → stocks ≤ 100%, risk ≤ the stock market's
  - Optimizer over 61 ETFs; SPY at the 25% cap
- **Say:** "Capacity protects money needed soon. Bonds don't help a goal 30 years away."

**3 · Assistant · mic · 60s**
> "Oh, I should mention I have two kids. I'll be paying about $10,000 a year for them out of this account for the next 15 years."

- Portfolio → **What changed:** stocks **86% → 70%**, bonds **2% → 20%**
- **Say:** "The $10k a year starts next year. The next 3 years, $30k, sits in bonds: 20%. Total risk drops to an 80/20 mix's. It's also a must-have goal: 88% → 71% funded, capacity 9.6 → 8.8, −0.25 per child → 8.3. Still above 7.1, so willingness sets the risk."
- **Fails →** *Try an example*, or My Profile → Personal details: 2 · $10,000 · 15

**4 · Scenarios → Past crises → 2008 crisis · 45s**
- **See:** **−39.2%**
- **Say:** "Real fund returns, Oct 2007 to Mar 2009, on a copy. The 86%-stock mix would have lost 51.1%."

**5 · Optimize · 45s**
- Point at **"beyond tangency, no borrowing"**
- **Say:** "Two-fund separation. λ 2.16 wants y\* = 173% in the tangency portfolio: borrowing 73%. Clients can't borrow, so it moves up the frontier instead. Sharpe 0.411 vs the max 0.413."

**6 · Close · 15s**
- "The AI listened and explained. Every number came from a rule you can read."

*Only if asked:* Optimize ↓ VaR/CVaR · Trade: rebalancing · My Profile: goals + odds

## Q&A

**The model**
- **Does the AI pick the ETFs?** No. GPT records the answers and explains. A deterministic optimizer picks the funds. Same answers, same portfolio (tested).
- **Why not historical returns?** They chase winners, and Markowitz amplifies the errors: 0.35 Sharpe in our backtest. We use equilibrium returns, the ones that make a 60/34/5/1 mix optimal (Black-Litterman prior).
- **How is risk estimated?** Ledoit-Wolf covariance, two years of daily returns.
- **How is risk tolerance measured?** Each answer → λ by its own formula, then a geometric mean. Any one answer counts.
- **Missing info?** Only age and amount are required. Defaults: risk 5.5, retire at 65. The assistant says what it assumed.
- **Dependents?** Three channels: the next 3 years of support sits in bonds; support paid from the account becomes a must-have goal; −0.25 capacity each (max 3, a policy constant in `models/personal.py`).
- **Underfunded, so why not fewer stocks?** Capacity protects money due soon. It applies in full to payments due now and fades to zero at 30+ years. For a distant goal, bonds only lower the chance. Saving more or retiring later raises it.
- **Same answer on every tab?** Yes. Goal chances, Scenarios and what-ifs all use the optimized portfolio, 2,000 futures, a fixed seed. Goals are in today's dollars (2% inflation).
- **Why doesn't income change the mix?** Savings count. Counting income too would double-count it. Income only checks RRSP/Roth limits.
- **Why is SPY exactly 25%?** It's the single-fund cap, which forces diversification.
- **A fund vanished after a small change?** Near-substitutes swap. The asset mix moves smoothly. Positions under 2% are dropped.
- **Can an aggressive client dodge the stock cap?** No. Total risk ≤ a stock/bond mix at that cap. Without that rule they piled into REITs, crypto and clean energy: Sharpe ≈ 0.

**Frontier & Sharpe**
- **Our Sharpe = the max Sharpe?** On the CML, every portfolio has the tangency's Sharpe. The demo client's y\* = 1.73 would need borrowing, so it moves up the frontier: 0.410 before the kids, 0.411 after, vs 0.413. A more cautious client (4.6/10) sits exactly on the CML: tangency + T-bills (tested).
- **Why does the frontier hug the CML?** CAPM equilibrium returns: every diversified portfolio earns about the market's reward per unit of risk.
- **Why "risky assets"?** T-bill ETFs are the risk-free asset, where the CML starts.
- **Sharpe under 1 is bad?** No, that's a hedge-fund rule. Since 2007: S&P 500 **0.53**, 60/40 **0.55**. A steady 1+ long-only means leverage, luck or an error (Madoff ≈ 2.5). Ours subtract the T-bill return actually earned each day.

**Results**
- **The demo client?** Since 2024, after the kids: Sharpe **0.77** vs **0.74** for a same-risk 80/20, 0.68 for 60/40. Worst fall −13%.
- **Backtests, 2007–2026?** Walk-forward, net of costs, no look-ahead. Our clients **0.47–0.52**; 60/40 0.55; equal weight 0.43; Markowitz 0.35.
- **Why does 60/40 edge you?** It's 100% US large caps, the best asset of 2007–26 (international stocks: 0.24). We hold the world, as equilibrium says. In exchange, the near-retiree's worst fall was **−23% vs −36%**.
- **Retirement only 68% on track after the kids?** $10k a year for 15 years cuts funding to 71%. It's the client's call: save **$3,260/yr more** or **retire at 68** → 80%+. Ask the assistant.
- **A new client with two years of history?** Walk-forward: their amount invested Jan 2024. Labelled as a demo. Planning uses today's amount.
- **Why do Current and Optimized differ?** Drift. Reviews are quarterly, after a 10% fall, or at 5% drift. See Trade.
- **The pension?** Judged against its liabilities (TLT proxy). Surplus volatility **10.9%** vs 60/40's 20.6%. Worst funded-ratio fall **−32%** vs −51%. Cost: 4.1% vs 7.7% a year.
- **Limitations?** Single-period mean-variance · no taxes beyond contribution limits and munis out of RRSP/TFSA/IRA · US-listed ETFs · two-year estimation window.
