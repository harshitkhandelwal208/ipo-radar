# Indian IPO structural research model

The release candidate contains no trained weights. Forecasts, probabilities and prediction intervals are unqualified for both Mainboard and SME issues at every stage.

The private pre-open study used 1,147 historical IPOs, including 527 Mainboard and 620 SME events. The challenger fits separate Extra Trees models with issue size and lot size. The reference uses median opening gain and loss frequency over the last 100 available outcomes in each segment.

In 24 chronological folds, 1,030 distinct held-out events had a pooled mean absolute error of 26.16 percentage points for the rolling median and 26.46 for the challenger. Other feature sets also failed to establish a reliable gain. Selection bias and unknown historical publication times limit interpretation. The final refit used all eligible records and supplies no independent test of future performance.

Keep research outputs private. A separate prospective cohort must establish point accuracy, interval coverage and calibration under a frozen protocol before any user-facing forecasts are considered. There is no production candidate promoted by this release.
