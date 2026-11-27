# RAFII — Risk-Environment-Adjusted Financial Inclusion Index

Replication package for:

> Sokira, T., Karbozova, A., & Manich, S. (2026). Risk-environment-adjusted financial inclusion: A composite index for fifteen countries. *Investment Management and Financial Innovations* (forthcoming).

RAFII is an access index (account ownership, card usage, mobile banking) adjusted for selected macroeconomic characteristics of the risk environment (non-performing loan ratio, Gini coefficient and, in the extended version, the World Cybercrime Index). Its structure (an access block and a risk block, fixed and substantively anchored normalization goalposts, and a partially compensatory geometric aggregation with an additive decomposition layer) can aggregate disparate macroeconomic indicators and be reproduced with other indicators, country sets or territories; the script demonstrates core, extended and within-country variants.

RAFII is a window-based composite referenced to 2021–2024, not a measure for a single common year, and not a comprehensive measure of the quality of financial inclusion. The full set of interpretive qualifications is given in the article, Section 2, *Scope of interpretation*.

> **Note on the name.** Versions 1.x of this package used the name *Quality-Adjusted Financial Inclusion Index (QAFII)*. From version 2.0.0 the index is called RAFII; the data, code logic and all results are unchanged.

## Contents

| Path | Description |
|---|---|
| `rafii_replication.py` | Single script that reproduces every computed table and every number reported in the article (identical to Appendix B) |
| `countries.csv` | Country-level inputs in source units (values of Appendix A, Table A1) |
| `tableA1_cell_values.csv` | Appendix A, Table A1: cell values with reference years, source flags and the derived mobile-banking rate per adult |
| `kazakhstan_internet_fraud.csv` | Internet-fraud cases and shares, Kazakhstan 2021–2025, with WDI population for rates per 100,000 adults (15+); input of Table 8 in the format of Table B1 |
| `table*.csv` | Pre-computed results of a full run, one file per table or panel of the article (see below) |
| `text_*.csv` | Pre-computed numbers quoted in the text of Sections 2 and 3 |
| `console_output.txt` | Complete console output of a full run |
| `requirements.txt` | Python dependencies |

The input data are also embedded in the script, so it runs on its own. A new run writes its results to a folder `output/`.

## How to run

```bash
pip install -r requirements.txt
python rafii_replication.py           # full run: 20,000 bootstrap/permutation draws, 10,000 Monte Carlo runs (~2 min)
python rafii_replication.py --fast    # quick test run with 1,000 draws
```

Python 3.10 or later. Random seed 2026 throughout. Results are printed and written to `./output/`; they should match the pre-computed CSV files in the repository. The CSV files keep full precision; the article reports values rounded to three decimals.

## Files and tables of the article

| Article | Title in the article | Function | File |
|---|---|---|---|
| Table 1 | Indicators, rationale, and stated limitations | — (descriptive) | — |
| Table 2 | Data sources and reference years | — (descriptive) | see `tableA1_cell_values.csv` |
| Table 3 | Normalization goalposts and distribution diagnostics | `table3_normalization` | `table3_normalization_diagnostics.csv` |
| Table 4 | Risk-environment-adjusted financial inclusion, window-based composite referenced to 2021–2024 | `table4_index` | `table4_index.csv` |
| Table 5 | Association between the access block and the risk indicators within the sample | `table5_associations` | `table5_associations.csv` |
| Table 6, Panel A | Methodological alternatives | `table6_panelA` | `table6_panelA_methodological_alternatives.csv` |
| Table 6, Panel B | Treatment of the NPL ratio | `table6_panelB` | `table6_panelB_npl_treatment.csv`, `table6_panelB_npl_treatment_ranks.csv` (ranks of all countries) |
| Table 6, Panel C | Temporal and source exceptions | `table6_panelC` | `table6_panelC_temporal_source_exceptions.csv` |
| Table 7 | Uncertainty analysis: median rank and 90% rank interval across 10,000 Monte Carlo runs | `table7_monte_carlo` | `table7_monte_carlo.csv` |
| Table 8 | Within-country variant for Kazakhstan: sensitivity of the digital component | `table8_kazakhstan` | `table8_kazakhstan.csv` |
| Table A1 | Cell values and reference years | — (input data) | `tableA1_cell_values.csv`, `countries.csv` |
| Table A2 | Normalized values and block scores | `table4_index` | `tableA2_normalized_values.csv` |
| Table B1 | Input format for the national digital risk indicator | — (format) | `kazakhstan_internet_fraud.csv` |
| Section 2, text | Shares of the average risk load; statistical coherence | `risk_balance` | `text_section2_risk_load_balance.csv`, `text_section2_coherence.csv` |
| Section 3, text | Share of each indicator in each country's risk load | `table4_index` | `text_section3_risk_load_shares.csv` |
| Section 3, text | Rank divergence, Table 5 note (leave-one-out, excluding Kazakhstan), Ukraine with 2021 risk values | `table4_index`, `table5_associations`, `ukraine_2021` | `console_output.txt` |

Column names: `A` access block; `R_core`, `R_ext` risk block (core, extended); `RAFII_core`, `RAFII_ext` index; `premium` additive minus geometric form; `RAFII_min` bottleneck bound; `a_*`, `r_*` normalized indicators; `dig_share` share of the digital indicator in the risk load.

## Normalization

Goalposts `(L, M, U)` map to 0, 0.5 and 1 with linear segments; values above `U` are capped at 1. For the NPL ratio the baseline is `(0, 5, 30)`: 5% is the EBA high-NPL threshold and 30% the median peak NPL ratio in systemic banking crises of low- and middle-income countries (Laeven & Valencia, 2018). For all other indicators `M` is the midpoint, so the scale is ordinary min–max with fixed goalposts.

## Interpretation of the uncertainty analysis

As stated in the article (Scope of interpretation, item 7), Monte Carlo rank intervals reflect only the methodological alternatives specified in the article (normalization, NPL upper goalpost, risk-block version, mobile-banking denominator, aggregation, weights). They do not represent measurement or sampling error in the data and are not probabilities of rank positions in a wider ranking.

## Data sources

Global Findex 2021; World Bank Digital Finance; IMF Financial Soundness Indicators via The Global Economy; World Bank WDI and Poverty and Inequality Platform; World Bank Poverty & Equity Brief for Ukraine (2025); national statistical sources for Belarus and Kazakhstan; World Cybercrime Index (Bruce et al., 2024); Committee on Legal Statistics and Special Accounts of the General Prosecutor's Office of Kazakhstan via Finprom.kz (2026). Full references and cell-level source flags are given in the article (Appendix A).

## License

Code: MIT License (see `LICENSE`). Compiled data: CC BY 4.0, subject to the terms of the original sources.
