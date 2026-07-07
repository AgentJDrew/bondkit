# bondkit

[![CI](https://github.com/AgentJDrew/bondkit/actions/workflows/ci.yml/badge.svg)](https://github.com/AgentJDrew/bondkit/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue)](https://www.python.org/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Typed](https://img.shields.io/badge/typing-strict%20mypy-brightgreen)](pyproject.toml)

A small, rigorously tested fixed-income analytics library: bond cash-flow
generation, day-count conventions, clean/dirty pricing, a robust
yield-to-maturity solver, analytical duration/convexity, and zero-curve
bootstrapping -- plus an optional Streamlit + Plotly dashboard for
exploring all of it interactively (see [Live demo](#live-demo)).

## Why this exists

Fixed-income math has a reputation for being "easy" until the details are
checked closely: day-count conventions that silently disagree by a day,
duration formulas that drift from their finite-difference cross-check,
curve bootstraps that don't actually reproduce the instruments they were
built from. bondkit is a from-scratch implementation built to get those
details right and prove it -- every core identity in the library (par
bond at par, zero-coupon duration equals maturity, analytical vs.
finite-difference duration/convexity, bootstrap-then-reprice) is asserted
in the test suite, not just implemented and hoped for.

This is a portfolio project demonstrating quantitative engineering
practice: correct market conventions, a typed and validated API, and a
test suite that checks the *math*, not just that the code runs.

## Scope and limitations

bondkit prices **plain-vanilla, fixed-rate, bullet-redemption bonds**:
fixed coupon, fixed frequency (annual/semiannual/quarterly), single
redemption of face value at maturity. It does **not** model:

- Callable, puttable, or convertible bonds, or sinking funds
- Floating-rate notes or any coupon indexed to a reference rate
- Credit/default risk, OAS, or option-adjusted anything
- Settlement/business-day calendars or holiday adjustment (coupon dates
  are calendar dates; no "modified following" roll convention)
- Multi-curve (OIS discounting vs. projection curve) frameworks

Within that scope, the pricing, risk, and curve math is implemented and
tested to the standard described below. See [Conventions](#conventions)
and [Validation](#validation) for exactly what is (and isn't) covered.

## Installation

```bash
pip install -e ".[dev]"   # editable install with test/lint/type-check tools
```

Requires Python 3.10+. Runtime dependencies are `numpy` and `scipy` only
(`scipy.optimize.brentq` for root-finding); dates use the stdlib
`datetime` module.

## Live demo

An optional interactive dashboard (`app/dashboard.py`, Streamlit +
Plotly) sits on top of the core library -- sidebar controls for the bond
and curve inputs, `st.metric` cards for price/YTM/duration/convexity/
DV01, and four charts: the price-yield curve, remaining cash flows, a
duration + convexity sensitivity view (actual reprice vs. the
first-order and second-order Taylor approximations), and the
bootstrapped zero curve against its input par yields. Dark themed
(`.streamlit/config.toml`), transparent-background Plotly figures with a
colorblind-friendly palette and unified hover.

**The dashboard is a strict add-on**: `streamlit`/`plotly` live only in
the `app` extra (`pip install -e ".[app]"`) and `app/requirements.txt` --
the core `bondkit` package keeps its numpy+scipy-only dependency
footprint regardless of whether the dashboard is installed.

Run it locally:

```bash
pip install -e ".[app]"
streamlit run app/dashboard.py
```

**Deploying to Streamlit Community Cloud:** point a new app at this
repository with main file path `app/dashboard.py` -- Streamlit Community
Cloud installs from `app/requirements.txt` automatically (it contains
`-e ..` so the core library installs alongside `streamlit`/`plotly`), and
`.streamlit/config.toml` at the repo root is picked up automatically for
the dark theme. No secrets or external services are required; every
number the app displays is computed live from the sidebar inputs.

## Quickstart

### Price a bond, solve its yield, get duration and convexity

```python
from datetime import date
from bondkit import Bond, DayCount, Frequency, modified_duration, convexity, dv01, yield_to_maturity

bond = Bond(
    face_value=100.0,
    coupon_rate=0.06,          # 6% annual coupon
    frequency=Frequency.SEMIANNUAL,
    issue_date=date(2020, 1, 1),
    maturity_date=date(2030, 1, 1),
    day_count=DayCount.THIRTY_360,
)

settlement = date(2026, 7, 1)

# Price from a yield.
dirty = bond.dirty_price(0.05, settlement)     # full/invoice price
clean = bond.clean_price(0.05, settlement)     # quoted price
accrued = bond.accrued_interest(settlement)
assert clean + accrued == dirty

# Solve for yield-to-maturity given a market price (Newton, Brent fallback).
ytm = yield_to_maturity(bond, price=dirty, settlement_date=settlement)
assert abs(ytm - 0.05) < 1e-8   # round-trips to ~1e-8

# Risk measures -- all analytical (closed-form), cross-checked in tests
# against finite-difference bumping.
d_mod = modified_duration(bond, 0.05, settlement)
c = convexity(bond, 0.05, settlement)
risk_per_bp = dv01(bond, 0.05, settlement)   # dollar price change per 1bp
```

### Bootstrap a zero-coupon curve and price a bond off it

```python
from datetime import date
from bondkit import Bond, DayCount, Frequency
from bondkit.curve import CurveInstrument, YieldCurve

valuation_date = date(2026, 1, 1)

# Par-priced coupon bonds as bootstrap inputs (illustrative rates).
instruments = [
    CurveInstrument(maturity_date=date(2026, 7, 1), coupon_rate=0.030, price=100.0),
    CurveInstrument(maturity_date=date(2027, 1, 1), coupon_rate=0.033, price=100.0),
    CurveInstrument(maturity_date=date(2028, 1, 1), coupon_rate=0.037, price=100.0),
    CurveInstrument(maturity_date=date(2031, 1, 1), coupon_rate=0.042, price=100.0),
]

curve = YieldCurve(valuation_date=valuation_date, day_count=DayCount.THIRTY_360)
curve.bootstrap(instruments)

curve.zero_rate(2.0)             # interpolated 2y zero rate
curve.discount_factor(2.0)       # corresponding discount factor
curve.forward_rate(1.0, 2.0)     # implied 1y-2y forward rate

# Price any bond off the full curve (each cash flow discounted at the
# curve's own rate for that date, not a single flat yield).
off_the_run = Bond(100.0, 0.038, Frequency.SEMIANNUAL, valuation_date, date(2033, 1, 1), DayCount.THIRTY_360)
price = curve.price_bond(off_the_run, valuation_date)
```

Runnable versions of both: [`examples/price_a_treasury_bond.py`](examples/price_a_treasury_bond.py)
and [`examples/build_a_yield_curve.py`](examples/build_a_yield_curve.py).

## Conventions

Every convention choice below is stated explicitly rather than left
implicit, since day-count and compounding conventions are pure market
convention with no single "correct" answer -- what matters is being
precise about which one is in force.

### Day-count conventions (`bondkit.daycount`)

`year_fraction(start, end, convention)` implements four conventions:

| Convention | Numerator | Denominator | Typical use |
|---|---|---|---|
| `30/360` (Bond Basis) | each month = 30 days | 360 | US corporate/agency bonds |
| `ACT/365F` (Actual/365 Fixed) | actual calendar days | 365, always | Some sterling markets, some analytics |
| `ACT/360` | actual calendar days | 360 | Money markets (bills, LIBOR/SOFR-linked) |
| `ACT/ACT` (ISDA) | actual calendar days | actual days in the calendar year(s) spanned (365 or 366), period split at each year boundary | ISDA swap conventions |

**30/360** applies the standard end-of-month adjustment: if the start
day is 31, it's treated as 30; if the end day is 31 *and* the (possibly
adjusted) start day is 30, the end day is also treated as 30.

**ACT/ACT (ISDA)** is implemented as the ISDA 2006 Definitions variant
(split-by-calendar-year, each piece weighted by 365 or 366), *not* the
ICMA/bond variant, because it can be computed from two dates alone,
matching bondkit's `year_fraction(start, end, convention)` signature --
the ICMA variant additionally requires the coupon frequency / reference
period as an input. This is stated explicitly in
[`daycount.py`](src/bondkit/daycount.py) module docstring.

Every day-count function is tested against hand-computed date pairs in
[`tests/test_daycount.py`](tests/test_daycount.py), including the case
that distinguishes ACT/365F from ACT/ACT (a full leap year gives exactly
1.0 under ACT/ACT but `366/365` under ACT/365F) and a period spanning a
leap/non-leap year boundary under ACT/ACT.

### Compounding and pricing

Cash flows are discounted using **periodic compounding at the bond's own
coupon frequency** (the standard "street convention" / bond-equivalent
yield): a cash flow `t` years from settlement is discounted by
`(1 + y/m) ** (-m*t)`, where `m` is the compounding frequency. Using a
continuous time `t` (via `year_fraction`) rather than an integer period
count is what lets the same formula price a bond at any settlement date
between coupons, including a short first ("stub") period.

### Coupon schedule generation

Coupon dates are generated by stepping **backward from maturity** in
`12/frequency`-month increments (the standard market practice), so that
if the issue-to-maturity span isn't an exact multiple of the coupon
period, the **first** period is the short/irregular one -- not the last.
Month-end arithmetic clamps to the last valid day of the target month
(e.g. one month back from Mar 31 lands on Feb 28/29), matching the
end-of-month convention implicit in 30/360.

### Yield curve interpolation (stated explicitly, per the task requirement)

**bondkit interpolates linearly on zero-coupon (spot) rates**, not
log-linearly on discount factors. When bootstrapping needs a discount
factor at a maturity between two curve nodes (including, mid-bootstrap,
between the last *solved* node and the node currently being solved for),
it linearly interpolates the zero rate between the two neighboring
points and converts that rate to a discount factor via the same
periodic-compounding formula used everywhere else in the library. This
keeps one discounting convention consistent across `Bond`, `pricing`, and
`curve`, at the (well-known, and here explicitly accepted) cost of the
small non-smooth-forward-rate artifacts that linear-on-zero-rate
interpolation is understood to produce, relative to log-linear-on-DF
interpolation. See the [`curve.py`](src/bondkit/curve.py) module
docstring for the full statement of this choice.

Beyond the first/last bootstrapped node, zero rates are **flat
extrapolated** (clamped to the nearest node's rate).

## Validation

Correctness claims below are all backed by tests in `tests/`, not just
asserted in prose.

- **Textbook example**, independently reproduced from first principles
  (not quoted from a calculator): a 20-year, 8% semiannual coupon bond
  priced to yield 10% gives **82.84091364600555** (n=40 periods, coupon
  4.00/period, periodic yield 5%: `4 * [(1-1.05⁻⁴⁰)/0.05] + 100*1.05⁻⁴⁰`).
  bondkit reproduces this to floating-point precision (~1e-13).
  [`test_pricing.py::TestTextbookExample`](tests/test_pricing.py)
- **Price → yield → price round-trip** to ≤1e-8 across premium, discount,
  par, zero-coupon, mid-period-settlement, and extreme-yield cases.
  [`test_pricing.py::TestPriceYieldRoundTrip`](tests/test_pricing.py)
- **Par bond prices at par**: a coupon bond priced at a yield equal to
  its own coupon rate, valued on any coupon date, prices to exactly 100
  (to 1e-8). [`test_pricing.py::TestParBondAtParYield`](tests/test_pricing.py)
- **Analytical duration & convexity vs. finite difference**: every
  duration/convexity value is cross-checked against a central-difference
  bump-and-reprice of the same bond, across multiple yields, including
  the textbook bond and a zero-coupon bond.
  [`test_risk.py::TestDurationVsFiniteDifference`](tests/test_risk.py)
- **Zero-coupon Macaulay duration == time to maturity**, the textbook
  identity (a single cash flow's PV-weighted average time to receipt is
  trivially its own time), checked at issue, mid-life, and across
  multiple yields. [`test_risk.py::TestZeroCouponMacaulayDuration`](tests/test_risk.py)
- **DV01 = modified duration × price × 0.0001**, cross-checked directly
  against the actual dollar price change for a real 1bp yield bump.
  [`test_risk.py::TestDv01Relation`](tests/test_risk.py)
- **Each day-count convention** against hand-computed date pairs,
  including the leap-year edge cases that distinguish ACT/365F from
  ACT/ACT. [`test_daycount.py`](tests/test_daycount.py)
- **Bootstrap-then-reprice**: bootstrapping a curve from a set of
  par-priced instruments and re-pricing every one of those instruments
  off the finished curve reproduces their original prices to ~1e-9,
  including edge cases (a single zero-coupon instrument, and the
  shortest/first instrument itself having an interior coupon before its
  own maturity -- the trickiest case for a bootstrap, since there's no
  shorter instrument yet to supply a node for that interior cash flow).
  [`test_curve.py::TestBootstrapReprice`](tests/test_curve.py)
- **YTM solver robustness**: the Brent fallback is exercised directly (by
  forcing Newton to fail via an initial guess on the compounding-domain
  boundary) and shown to still recover the correct yield, plus a genuine
  `ConvergenceError` path when the root-finder is starved of iterations.
  [`test_pricing.py::TestYtmBrentFallback`](tests/test_pricing.py)
- **Input validation**: negative face value, negative coupon, bad
  frequency, non-positive PV, maturity ≤ settlement, unknown day-count
  convention -- all raise a specific `ValidationError` (never a bare
  assertion or silent wrong answer).
- **Dashboard smoke tests**: the optional Streamlit app is run end-to-end
  through Streamlit's own `AppTest` harness and every one of its four
  required chart-building functions is called directly against the real
  library, asserting each produces a valid Plotly figure with data --
  proves the visualization layer actually works against bondkit, not
  just that it imports. [`test_dashboard_smoke.py`](tests/test_dashboard_smoke.py)
  (skipped automatically if the `app` extra isn't installed).

Run the suite yourself:

```bash
pip install -e ".[dev]"
pytest -v                                        # 133 tests (129 core + 4 dashboard smoke)
pytest --cov=bondkit --cov-report=term-missing   # 94% line coverage (core library)
mypy                                              # strict mode, 0 errors
ruff check .                                      # 0 findings
```

## API surface

| Module | Contents |
|---|---|
| `bondkit.daycount` | `DayCount` enum, `year_fraction(start, end, convention)` |
| `bondkit.schedule` | `Frequency` enum, `generate_coupon_dates`, `build_periods` |
| `bondkit.bond` | `Bond` (cash flows, accrued interest, clean/dirty price, current yield) |
| `bondkit.pricing` | `discount_factor`, `price_from_yield`, `yield_to_maturity` |
| `bondkit.risk` | `macaulay_duration`, `modified_duration`, `dollar_duration`, `dv01`/`pv01`, `convexity`, `price_change_for_yield_shift` |
| `bondkit.curve` | `CurveInstrument`, `YieldCurve` (bootstrap, zero rates, discount factors, forward rates, curve-based pricing) |
| `bondkit.exceptions` | `BondKitError`, `ValidationError`, `ConvergenceError` |
| `app/dashboard.py` *(optional, `[app]` extra)* | Streamlit + Plotly dashboard: sidebar inputs, metric cards, and the four required charts, all computed via the modules above |

Every public function/class is fully type-hinted (`py.typed` marker
included; `mypy --strict` passes with zero errors) and raises a specific
`bondkit.exceptions` type on invalid input rather than a bare
`ValueError`/`AssertionError`.

## References

- Fabozzi, Frank J. *Bond Markets, Analysis, and Strategies*, 9th ed.
  Pearson. -- primary reference for pricing, yield measures, duration/
  convexity (Ch. 2-4), and the term structure / bootstrapping (Ch. 5).
- ISDA, *2006 ISDA Definitions*, Section 4.16 -- day-count fraction
  definitions (Actual/Actual (ISDA), Actual/360, Actual/365 (Fixed)).

## License

MIT © 2026 Andrew Lazzeroni. See [LICENSE](LICENSE).
