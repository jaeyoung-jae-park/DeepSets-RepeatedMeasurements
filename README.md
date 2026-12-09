# DeepSets-RepeatedMeasurements

Repository for repeated-measurements physical activity analyses across two cohorts, covering day-level aggregation/DeepSets methods and minute-level DeepSets models with attention and pooling mechanisms. 

This repository accompanies: Park J, Kang S, Yakkanti R, Garcia AV, "A Deep Set-Based Aggregation Approach for Repeated Measurements: Insights from Variable-Length Wearable Device-Measured Physical Activity Data," *npj Digital Public Health*, accepted in Nov 2026.

---

## Repository Structure

```text
RepeatedMeasurements/
├── data/
│   ├── cohort1_DiffWalk_exclude0last_dailyPA.csv
│   ├── cohort1_DiffWalk_exclude0last_otherfeatures.csv
│   ├── cohort2_LowFunction_exclude0last_dailyPA.csv
│   ├── cohort2_LowFunction_exclude0last_otherfeatures.csv
│   └── tmp
├── Creating_min_lev_raw.py
├── Method1_SimpleAggregation.R
├── Method2_VarianceAdjustedAggregation.R
├── Method3_DeepSets.py
├── PA-Cohort1-min-DS-attention-mtx.py
├── PA-Cohort1-min-DS-attention.py
├── PA-Cohort1-min-DS-gated.py
├── PA-Cohort1-min-DS-meanpooling.py
├── PA-Cohort2-min-DS-attention-mtx.py
├── PA-Cohort2-min-DS-attention.py
├── PA-Cohort2-min-DS-gated.py
└── PA-Cohort2-min-DS-meanpooling.py
```

---

## Data Setup

### Included Files (`data/`)
The `data/` directory provides daily physical activity (`dailyPA`) and covariate/other feature files for both cohorts:
* `cohort1_DiffWalk_exclude0last_dailyPA.csv`
* `cohort1_DiffWalk_exclude0last_otherfeatures.csv`
* `cohort2_LowFunction_exclude0last_dailyPA.csv`
* `cohort2_LowFunction_exclude0last_otherfeatures.csv`

### Minute-Level NHANES Data
Because raw minute-level files are large, they are not stored directly in the repository. Download the examination data from the CDC NHANES cycles:
* **NHANES 2011–2012:** https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component=Examination&CycleBeginYear=2011
* **NHANES 2013–2014:** https://wwwn.cdc.gov/nchs/nhanes/search/datapage.aspx?Component=Examination&CycleBeginYear=2013

Once downloaded, run `Creating_min_lev_raw.py` to prepare the raw minute-level dataset (`min_lev_raw`) before running the minute-level scripts.

---

## Analysis Scripts

### Day-Level Analyses
* **`Method1_SimpleAggregation.R`** — Day-level simple aggregation analysis.
* **`Method2_VarianceAdjustedAggregation.R`** — Day-level variance-adjusted aggregation analysis.
* **`Method3_DeepSets.py`** — Day-level DeepSets modeling.

### Minute-Level Analyses (Cohort 1 & Cohort 2)
* **Mean Pooling:**
  * `PA-Cohort1-min-DS-meanpooling.py`
  * `PA-Cohort2-min-DS-meanpooling.py`
* **Gated Attention:**
  * `PA-Cohort1-min-DS-gated.py`
  * `PA-Cohort2-min-DS-gated.py`
* **Self-Attention:**
  * `PA-Cohort1-min-DS-attention.py`
  * `PA-Cohort2-min-DS-attention.py`
* **Attention Matrix Interpretation:**
  * `PA-Cohort1-min-DS-attention-mtx.py`
  * `PA-Cohort2-min-DS-attention-mtx.py`
