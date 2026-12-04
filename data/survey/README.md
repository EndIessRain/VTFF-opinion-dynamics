# Scenario-based behavioural experiment: human responses

`human_responses_anonymized.csv` holds the 55 responses to the online questionnaire (September 2026), exported from the survey platform. Personal fields of the export (IP address, submission time, source) were removed; no names or contact details were collected.

Columns:

- `序号`: response number assigned by the platform
- `所用时间`: completion time (seconds), used for the exclusion rule
- one column per questionnaire item, headed by the original Chinese item text; answers are coded as option numbers (1 = first option), sliders as the selected value, and multiple-choice member lists as text

The questionnaire materials (Chinese original) and the answer key are in `scripts/experiments/survey_validation/results_v4/人类问卷/` (`问卷星导入_V4_极端.txt`, `答案钥匙_V4_极端.txt`); an English translation of every item is given in the Supplementary Information.

Exclusion rules, as implemented in `scripts/paper_stats/stats_batch5.py`: completion time below 180 s (300 s as a robustness check), a wrong answer to the attention-check item 24, or an estimate in item 21 that is off by two or more categories. Fifty responses remain.

The statistics reported in the paper are computed by `scripts/paper_stats/stats_batch5.py`, which also analyses the AI-generated questionnaires (`scripts/experiments/survey_validation/results_v4_variant0/` and `results_v4/survey_results_v4.json`).
