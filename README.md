# JAM: Finding Finance Gaps

Using data to explore financial access and environmental measures.

## The challenge
How can financial technology providers expand access to financial services and support business growth while encouraging responsible consumption, resource-efficient production and environmentally sustainable investment?

## Our approach
Our prototype has two separate analyses:

1. **Adults:** estimates how likely an adult is to have an account at a bank, a similar institution or through mobile money.
2. **Countries:** compares account ownership with two environmental measures to find countries for further investigation.

## Code

### `individual_model.py`: main model
- Uses sex, age, education, household income group, work status, the urban/rural field, region and country income group.
- Leaves account, payment, saving and borrowing answers out of the inputs, to avoid giving away the answer.
- Checks account ownership calculated from the adult data against the country file.
- Tests on countries left out of training, using five-fold grouped cross-validation.
- Compares a baseline, logistic regression and gradient boosting. The main model is gradient boosting without digital access inputs. A second version adds internet use and the `con1` field.
- Reports feature importance, performance by group and calibration.

### `solution.py`: country analysis
- Includes an earlier model that estimates account ownership for population groups.
- Combines percentile ranks of forest land share and irrigated agriculture water use efficiency into an environmental proxy score.
- Picks countries with account ownership below the median and a score at or above the median.
- Tests 27 combinations of cut-offs and weights.

### `chart.py`: country chart
Draws one point per country, showing account ownership, the environmental proxy score and how often the country was selected.

## Key results

### Adult model
Data: 144,090 adults in 140 economies.

| Measure (survey-weighted) | Main model |
|---|---|
| AUC on unseen economies | 0.801 |
| Median within-economy AUC (115 eligible economies) | 0.729 |
| Brier score (lower is better) | 0.159 |

- In the 20% of adults ranked least likely to have an account, **62.3% had none, compared with 29.0% overall**.
- This group included 43.0% of the adults without accounts in the weighted sample.
- The model relied most on region and education. This does not show that they cause account ownership.

### Country analysis
- 135 countries had both environmental measures.
- 28 were candidates under the main setting.
- 7 were selected in all 27 settings: Sierra Leone, Congo (Dem. Rep.), Cambodia, Guatemala, Albania, Bolivia and Nepal.

## Notes on use
- The model should not be used for targeting in South Asia, where it performed poorly (AUC 0.486).
- Low predicted probabilities underestimated observed account ownership.
- The analyses cover adults and countries. They do not assess businesses, loan eligibility or sustainable behaviour.
- The environmental score is a two-measure country proxy.

## How a fintech could use this next
1. Choose places and groups to investigate.
2. Learn what stops people and small businesses from using financial services.
3. Test suitable savings and payment services.
4. With consent, collect and check business information on finances, energy, water and waste.
5. Measure whether access and business growth improve and waste falls.

These steps are proposals that still need testing.

## Data (not included in this repository)
| Save as | Source |
|---|---|
| `GlobalFindexDatabase2025.csv` | [Global Findex 2025 country data](https://www.worldbank.org/en/publication/globalfindex/download-data) |
| `findex_data.csv` | [Global Findex 2025 adult microdata](https://microdata.worldbank.org/catalog/7860) |
| `imf_data.csv` | IMF environmental data: https://data.imf.org/api/platform/v2/engine/data/sync/ott/66877ee4-64ea-4ef2-89f3-f91f4e7c06ed |

Follow each provider's terms of use.

## How to run
Requires Python with `pandas`, `numpy`, `scikit-learn` and `matplotlib`.

Put the three data files in the same folder as the scripts, then run:

```
python solution.py
python chart.py
python individual_model.py
```

Close the chart window to let `chart.py` finish. Run it after `solution.py`, because both save `quadrant_chart.png`.

## Output files
| Script | Saves |
|---|---|
| `solution.py` | `country_results.csv`, `quadrant_chart.png` |
| `chart.py` | Improved `quadrant_chart.png` |
| `individual_model.py` | `individual_importance.csv`, `fairness_by_group.csv`, `calibration_chart.png` |

## Team
**JAM**
