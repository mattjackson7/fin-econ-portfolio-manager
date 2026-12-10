# Live demo cheat sheet (5–7 min)

## Before class (10 min)
- [ ] Codespace idle timeout set to **240 min** (GitHub → Settings → Codespaces). Never save a file during the demo: saving restarts the app.
- [ ] **Restart the app** after any code change or pull: `pkill -f "streamlit run"; streamlit run app/Home.py`. Then open **port 8501**. Only one app should be running; a second one shows up on 8502 with old code.
- [ ] `OPENAI_API_KEY` and `ELEVENLABS_API_KEY` set. Assistant tab loads, mic icon visible.
- [ ] **Warm-up:** Assistant → *Try an example* ×2 → open Portfolio → My Profile → **Reset everything**. Loads are now instant.
- [ ] Mic permission granted in *this* browser. Zoom 125%. Other tabs closed. Phone hotspot ready.
- [ ] "Read replies aloud": on only if the room's audio works. It reads the first paragraph only.
- [ ] Start on the **Assistant** tab with an empty chat.

## Run of show
**1. Intake by voice · Assistant · ~75s**
- Click the mic and read line 1:
  > "Hi! I'm 35 and I've got about $150,000 to invest right now. I'm putting in around $15,000 a year until I retire at 65. I have two big goals: an $80,000 down payment on a house when I'm 40, and $5,000 a month in retirement income from 65 to 90. On risk, I could live with about a 30% drop in a bad year, I'd want roughly 90% in stocks, and I'd rate myself an 8 out of 10."
- *Say:* "GPT only listens. It turns my words into validated answers. It never picks funds."
- *Expect:* **85% stocks · 4% bonds · 11% real assets**. Home: $150k invested Jan 2024 → **~$219k** today (real backtest).
- *If the mic or reply fails:* click the small **Try an example** (bottom right). It sends the same line and always ends with this portfolio.

**2. Why this portfolio · click "See how it was built", then scroll down past the chart · ~90s.** Walk the numbered steps:
1. Willingness **7.1**: three answers, each converted by a formula, then averaged.
2. Goals **88% funded**, so capacity is **6.8**.
3. Risk used = the lower of the two = **6.8**, which gives λ = 2.42. *"We never take more risk than the goals can absorb."*
4. Horizon **36 yrs**, so up to 100% stocks is allowed, and total risk is capped at the stock market's. Ceilings, not targets.
5. The optimizer maximizes return − λ/2·variance over 63 ETFs. SPY is at the 25% cap.

**3. Live change · Assistant · ~60s**
- Read line 2:
  > "Oh, I should mention I have two kids. I'll be paying about $10,000 a year for them out of this account for the next 15 years."
- Open Portfolio and scroll down. The **What changed** card (above the steps) shows **stocks 85% → 44%**.
- *Say:* "Dependents count in two places:
  - the $10k/yr becomes a must-have goal, so goals are **88% → 71%** funded and capacity drops from **6.8 to 5.1**;
  - each dependent takes off 0.25, so **4.6**."
- *If it fails:* **Try an example** again, or My Profile → Personal details: 2, $10,000, 15.

**4. Stress test · Scenarios → Past crises → "2008 crisis" · ~45s.** Show the loss and goal odds before and after. *"Real fund returns from Oct 2007 to Mar 2009, applied to a copy of the portfolio."*

**5. Efficient frontier · Optimize · ~45s.** Point at the label: **"= 73% tangency + 27% T-bills"**. *"Two-fund separation: everyone holds the tangency portfolio; risk aversion only sets how much goes in T-bills. y\* = (E[r_T] − r_f) ÷ (λσ_T²) = 73%. On the CML, so the same Sharpe as tangency."*

**6. Close · 15s.** "The AI listened and explained. Every number came from a rule you can read."

*Only if asked:*
- **Optimize:** VaR/CVaR (scroll down).
- **Trade:** rebalancing trades.
- **My Profile:** goals with their odds; every answer editable.

## Professor Q&A
- **Does the AI pick the ETFs?** No. GPT fills in the profile and explains. A deterministic optimizer picks the funds. Same answers, same portfolio, every time (tested).
- **Why not historical returns?** They chase recent winners, and mean-variance amplifies their errors. We use equilibrium returns that make a standard 60/34/5/1 mix optimal (the Black-Litterman prior).
- **How exactly do dependents count? Why 0.25?**
  - Two channels: −0.25 capacity each (max 3), and any support paid from the account becomes a must-have goal.
  - 0.25 is a deliberate, small policy choice. It tilts the plan without overriding it, and the constant lives in one file (`models/personal.py`).
  - If willingness is already lower than capacity, dependents alone won't change the mix. That's by design.
- **Why doesn't income change the mix?** We use what you actually *save* each year. Counting income too would double-count it. Income only checks RRSP/Roth limits.
- **A fund disappeared after a small change?** Similar funds are near-substitutes, so the optimizer swaps between them. The asset-class mix moves smoothly. Duplicates are removed and positions under 2% are dropped.
- **Why does our Sharpe equal the max Sharpe?** Textbook: every portfolio on the CML has the tangency's Sharpe. After the kids, y\* = **0.73**, i.e. 73% tangency + 27% T-bills (it holds T-bill ETFs). Before the kids, y\* = **1.54**, which would mean borrowing 54%. Long-only, it moves up the frontier: Sharpe **0.410 vs 0.412**.
- **Why is the frontier so close to the CML?** Equilibrium (CAPM) expected returns: every diversified portfolio earns about the market's reward per unit of risk, so the risky frontier hugs the CML. With raw historical means it would bow away, but that's error-maximizing.
- **Why is the curve 'risky assets'?** As in the textbook: T-bill ETFs are the risk-free asset, so they're the CML's starting point, not part of the frontier. Change the risk-free rate and the tangency moves.
- **Why is SPY exactly 25%?** It's the single-fund cap, which forces diversification.
- **Backtests?** Walk-forward since 2007, net of costs: 60/40 Sharpe 0.69, equal weight 0.55, plain Markowitz 0.44.
- **New client, but two years of performance?** A walk-forward backtest: their amount invested in Jan 2024 and managed with only data known at each date. Labelled as a demo. Planning uses the amount they have today.
- **Aren't Sharpe ratios under 1 bad?** No: that's a hedge-fund rule of thumb. Since 2007 the S&P 500's Sharpe is **0.53** and 60/40's **0.56**. A long-only fund claiming a steady 1+ means leverage, luck or an error (Madoff: ~2.5). All our Sharpe ratios subtract the T-bill return actually earned each day.
- **The demo client's Sharpe?** Since 2024 (T-bills 4.2%): after the kids **0.70**, against **0.59** for a same-risk 45/55 stock/bond mix and 0.68 for 60/40. Before the kids 0.67, against 0.74 for an 80/20: in 2024–26 US large caps beat everything, so diversifying abroad and into small caps cost a little. Expected: **0.41** (equilibrium returns calibrated so a balanced mix earns its long-run historical ~0.4).
- **Can an aggressive client dodge the stock limit?** No. Total risk is capped at a plain stock/bond mix at that limit (the stock market's at 100%). Without it, a capped client loaded up on REITs, crypto and clean energy and earned a realized Sharpe of about zero.
- **What if the client leaves things out?** Only age and amount are required. Missing risk answers → average (5.5); no goals → retirement at 65. The assistant says what it assumed.
- **Why do Current and Optimized differ?** Holdings drift between reviews. Reviews happen quarterly, immediately after a 10% fall, and whenever 5% has drifted. The Trade tab shows the trades.
- **60/40 has a higher Sharpe than some clients?**
  - Each client holds the risk their profile calls for, so compare at equal risk.
  - Near-retiree: Sharpe 0.75 vs 60/40's 0.69, and a −22% vs −36% max drawdown.
  - Young professional: mostly stocks by design, so more return and a deeper drawdown.
  - Plain Markowitz, which uses historical returns: Sharpe 0.44. That's why we use equilibrium returns.
- **How do you benchmark the pension?** Against its liabilities, not on Sharpe: it minimizes *surplus* risk (assets − liabilities, TLT as the liability proxy). Since 2007, surplus volatility is **10.9%** vs 60/40's **20.6%** and a 50/50 TLT/SPY LDI mix's **14.0%**. Worst funded-ratio fall: **−32%** vs **−51%**. The cost is return: 4.1% vs 7.7% a year.
- **Look-ahead bias?** None. Every rebalance only sees past data.
- **How is risk estimated?** Ledoit-Wolf shrunk covariance of the last 2 years of daily returns.
- **How is risk tolerance measured?** Each kind of answer has its own formula converting it to risk aversion. They're combined as a geometric mean. Any one answer counts.
- **Limitations?** Say it plainly: single-period mean-variance, no tax modelling beyond contribution limits, US-listed ETFs only, a two-year estimation window.
