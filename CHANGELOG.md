# Changelog

## 2.0.0 — 2026-11-28
- Index renamed from *Quality-Adjusted Financial Inclusion Index (QAFII)* to *Risk-Environment-Adjusted Financial Inclusion Index (RAFII)*, following the revised article.
- Script renamed `qafii_replication.py` → `rafii_replication.py`; function `qafii()` → `rafii()`; output columns `QAFII_*` → `RAFII_*` (`table4_index.csv`, `table8_kazakhstan.csv`).
- Pre-computed outputs and `console_output.txt` regenerated with a full run (seed 2026). All numerical results are identical to version 1.0.0.
- Output files renamed after the tables and panels of the article: `table3_normalization_diagnostics.csv`, `table6_panelA_methodological_alternatives.csv`, `table6_panelB_npl_treatment.csv` (+ `_ranks`), `table6_panelC_temporal_source_exceptions.csv`, `tableA2_normalized_values.csv`; numbers quoted in the text moved to `text_section2_*.csv` and `text_section3_risk_load_shares.csv` (formerly `decomposition_risk_shares.csv`).
- Row and column labels aligned with the article (Tables 3, 5, 6, 8); BCa intervals written as `[lower, upper]`.
- Added columns present in the article: goalposts and reference points in Table 3, `rank ext.` in Table 7, block scores `A`, `R_core`, `R_ext` in Table A2 (rows ordered as in the article).
- Added `tableA1_cell_values.csv` (Table A1 with reference years and source flags).
- No changes to input data (`countries.csv`, `kazakhstan_internet_fraud.csv`) or to the computation.

## 1.0.0
- Initial release (as QAFII).
