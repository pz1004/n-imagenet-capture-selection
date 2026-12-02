# Recording-control statistics

This replay regenerates the absolute block accuracies, per-item cutoff comparisons, calibration forecast and precision calculations for the N-ImageNet recording study. It uses derived tables in the public repository. A CPU is sufficient. No raw recordings, images, model weights or downloaded score arrays are needed.

## Run

Use Python 3.11 or later with NumPy, pandas and SciPy. From the repository root run

    OPENBLAS_NUM_THREADS=1 python extensions/recording_controls/stats/replay.py --repo . --output /tmp/n-imagenet-recording-stats

If working from an extracted copy of this analysis, pass its replay.py path and point --repo at the public checkout. The program checks 55 input SHA-256 digests, reconstructs the statistics, evaluates the supplemental 10,000-draw precision check, and compares all regenerated CSV fields and NPZ arrays with the included numerical results. The output directory receives the new tables, paired draws, independent checks and a receipt. Run in a fresh output directory. The source dependencies were already present at the v1.11.0 tag.

## Outputs

- absolute.csv reports the accuracy of stopping, continuing and using the square for all 36,000 photographs, with directed or expected random requests at 30%, under both replacement and probability averaging. Four budgets cover 30,000 and 60,000 events, 11.442 ms and 20 ms. An incomplete requested block retains the first prediction.
- cutoff.csv and the three cutoff NPZs report cutoffs, request counts, rates and horizontal- or square-minus-continuation accuracy differences. Each class bootstrap draw refits the numeric cutoff on the 4,500 policy-calibration photographs and applies it per item on the 36,000 test photographs. If the two calibration order statistics coincide, ties are accepted.
- forecast_eventclip.csv and its NPZ give retrospective calibration forecasts from EventCLIP and their paired errors.
- per_state_moments.csv gives signed gain and correctness discordance on the calibration requests for each fixed classifier and adapted fit. label_budget.csv reports independent-sampling estimates, calibration-only whole-class design effects, requested labels and randomly sampled arrival labels for four target half-widths. label_widths.csv compares independent approximations with the empirical forecast-only and forecast-minus-test intervals across nested sample sizes. The adapted projections count the union of photographs requested by the five models, so overlapping labels are counted once. Its conditional second moment includes the covariance between the five signed contributions. Projection assumes similar future variance and sampling structure.
- selector_bias.csv reports the point estimate, bootstrap mean, mean-minus-point bias and bias-corrected percentile interval for the exploratory histogram selector. The midrank correction handles ties and uses no acceleration. The upper corrected endpoint is close to the largest of the 2,000 simulated values.
- mc_resolution.csv reconstructs the original retrospective one-point equivalence and allocation families. mc_precision_10000.csv and its NPZ extend the same calculation to 10,000 draws and verify the first 2,000 against the original public arrays. The additional run checks Monte Carlo precision with unchanged hypotheses.

Every confidence interval is in cohort percentage points unless it describes a request rate. The uncertainty in the label-budget calculation is the uncertainty of the calibration forecast. Forecast error on a finite test sample includes the test variance and covariance. Planning costs assume the selected observations are labeled systematically. A photograph on which the two actions predict the same class has known zero difference in correctness.
