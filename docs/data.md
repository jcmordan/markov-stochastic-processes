# Where the data comes from

This page explains, in simple words, what data we use, who made it, how we got it, and what its limits
are. All numbers in the notebook come from the file `data/fred_snapshot.csv`, described below.

## 1. The chain of sources

```
US households  →  Current Population Survey (CPS)  →  Bureau of Labor Statistics (BLS)  →  FRED  →  our snapshot CSV
  (people)         (monthly interview)                 (official statistics)            (free website)   (data/)
```

1. **The survey — CPS.** Every month the US Census Bureau interviews about 60,000 households for the
   Bureau of Labor Statistics. For each adult (16 years or older) the survey records one state:
   **Employed (E)**, **Unemployed (U)** or **Not in the labor force (N)**. The official unemployment rate
   comes from this survey.
2. **The flows — BLS.** Households stay in the survey for several months, so about 3 of every 4 people
   interviewed this month were also interviewed last month. BLS **matches the same people in two
   consecutive months** and counts how many moved from each state to each state (for example, E last
   month → U this month). These counts are the **labor force status flows**. BLS publishes them
   seasonally adjusted, in **thousands of persons**.
3. **The website — FRED.** FRED (Federal Reserve Economic Data, Federal Reserve Bank of St. Louis)
   republishes the BLS series for free. We download each series as a CSV file, with no account or API
   key: `https://fred.stlouisfed.org/graph/fredgraph.csv?id=<SERIES_ID>`
4. **Our snapshot.** We saved all series in one file, `data/fred_snapshot.csv`, so the demo works
   without internet and always gives the same numbers.

## 2. The series we use

### Flows (9 series → the 3 × 3 table of moves)

Each value = thousands of people who were in the **From** state last month and are in the **To** state
this month. All are monthly, seasonally adjusted, and start in **February 1990** (the first month with
a "last month" to compare with).

| From \ To | E (Employed) | U (Unemployed) | N (Not in labor force) |
|---|---|---|---|
| **E** | `LNS17000000` | `LNS17400000` | `LNS17800000` |
| **U** | `LNS17100000` | `LNS17500000` | `LNS17900000` |
| **N** | `LNS17200000` | `LNS17600000` | `LNS18000000` |

FRED titles, checked on 2026-11-29: "Labor Force Flows Employed to Employed", "… Unemployed to
Employed", "… Not in Labor Force to Employed", and so on for all 9 cells.

### Stocks and other series (to check the model)

| Series ID | FRED title | Units | Used for |
|---|---|---|---|
| `CE16OV` | Employment Level | Thousands of persons | Real number of employed people |
| `UNEMPLOY` | Unemployment Level | Thousands of persons | Real number of unemployed people |
| `LNS15000000` | Not in Labor Force | Thousands of persons | Real number of people not in the labor force |
| `UNRATE` | Unemployment Rate | Percent | Compare our forecasts with reality |
| `UEMPMEAN` | Average Weeks Unemployed | Weeks | Compare with our Geometric model of unemployment duration |

Note: BLS calls the first two series `LNS12000000` and `LNS13000000`. FRED publishes the same data under
the IDs `CE16OV` and `UNEMPLOY`, so we use those.

## 3. The snapshot file

- **File:** `data/fred_snapshot.csv`
- **Downloaded:** 2026-11-29
- **Rows:** one per month, from 1990-01-01 to 2026-10-01 (442 rows). The date is the first day of the
  month.
- **Columns:** `date` + one column per series ID above (14 columns).
- **Empty cells:**
  - January 1990 has no flows (the flows start in February 1990).
  - **October 2025** is empty in every series. BLS did not run the survey that month because of the
    US federal government shutdown.
  - **November 2025** is empty in the 9 flow series only. A flow needs the same people in two months
    in a row, and October was missing.

  The code skips empty months. It does not fill them with guesses.

## 4. How we turn flows into probabilities

For a chosen period (for example 1990–2019) we **add up the monthly flow counts** for each cell of the
3 × 3 table. Then we divide each row by its row total, so each row adds up to 1:

```
P[i, j] = (people who moved from i to j) / (all people who started in i)
```

This is the **maximum likelihood estimate** of the transition matrix P (see `docs/glossary.md`).

## 5. Why flows do not match the stock levels exactly

If you add the flows that **start** in E (E→E + E→U + E→N), you get a number close to, but not
equal to, the number of employed people in the stock series. Reasons:

- **The matched sample is smaller.** Flows only count people interviewed in both months. Some people
  are only in the survey once.
- **The population changes.** People turn 16, die, move to or from the US, or enter or leave
  institutions (like the army or prison). These people are in the stocks but not in the 3 × 3 table.
- **Adjustments.** Stocks and flows are seasonally adjusted separately, and BLS updates population
  estimates every January.

**How big is the gap?** We measured it in the snapshot (function `flow_stock_gap` in
`src/markov_labor/data.py`). The median gap is very small: about −0.02% for E, −0.02% for U and
−0.23% for N. BLS adjusts the published flows so that they agree closely with the stock levels, but some
single months have bigger gaps.

This is why we **row-normalize**: we only use the flows to learn the **probabilities** of moving, not
the number of people. To compare with reality, we start from the real share of people in E, U and N
(from the stocks) and apply the probabilities.

## 6. How to refresh the data

The notebook loads the snapshot by default. To get the newest months, run the optional
"Refresh from FRED" cell (it needs internet). It downloads the same 14 series and replaces the
snapshot. New data can change the results a little, so the numbers in the paper come from the
snapshot dated above.

## 7. Credits

- U.S. Bureau of Labor Statistics, *Current Population Survey: Labor Force Status Flows*.
  https://www.bls.gov/cps/cps_flows.htm
- Federal Reserve Bank of St. Louis, *FRED, Federal Reserve Economic Data*. https://fred.stlouisfed.org
- The data is public. FRED asks users to cite the original source (BLS) and FRED.
