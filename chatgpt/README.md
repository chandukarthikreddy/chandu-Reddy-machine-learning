MLNN Classification Experiment

DIRECTORY SETUP

Place ml_pipeline.py and requirements.txt inside the code
directory.

Place the supplied Excel workbook inside the data directory
beside the code directory.

Install the packages listed in requirements.txt.


EXECUTION

Open a terminal inside the code directory and run

python3 ml_pipeline.py


DATA PARTITIONS

The original workbook contains 776 observations.

After exact raw duplicate removal there are 768 observations.

The original stratified cuts are preserved using random
seed 709.

The 78/22 cut contains 479 main training observations,
120 reserved curve validation observations and 169
outer test observations.

The 65/35 cut contains 399 main training observations,
100 reserved curve validation observations and 269
outer test observations.

The reserved curve observations remain permanently excluded
from the main fits and every cross validation fold within
their respective cuts.

There is no final refit using the reserved curve observations.


INVALID AGE OBSERVATIONS

Excel row 15 contains an Age value of 500.

In the 78/22 cut, row 15 belongs to reserved curve validation.
It is excluded from the main fit and all main cross
validation folds.

In the 65/35 cut, row 15 belongs to main training.
It is included in the final main fit and participates in
the five fold cross validation procedure.

Excel row 91 contains an Age value of negative 25.

In the 78/22 cut, row 91 belongs to main training.
It is included in the final main fit and participates in
the five fold cross validation procedure.

In the 65/35 cut, row 91 belongs to the outer test.
It is excluded from the main fit, cross validation and
reserved curve validation.

Both invalid Age measurements are masked as missing
before imputation.

The original Excel row numbers are retained for all checks.


PREPROCESSING

Missing text is recovered from the raw workbook.
Exact original row copies are removed.

Zero Glucose, Blood Pressure, Skin Thickness, Insulin
and BMI values are masked as missing.

Age values outside 18 to 100 inclusive are masked as missing.

Missingness indicators are captured before imputation
during both fitting and transformation.

IterativeImputer uses Ridge regression with alpha 1
and random seed 709.

RobustScaler is fitted after imputation.

The eight binary missingness indicators are appended
without scaling.

All learned preprocessing is fitted exclusively within
the relevant training pipeline.


MODEL TRAINING

Random Forest and XGBoost are compared using default
and tuned configurations.

Five fold cross validation is stratified and shuffled
using random seed 709.

Grid search selects parameters using ROC AUC.

Both classifiers are unweighted and use one worker.

Native numerical computation is restricted to one thread.

XGBoost explicitly uses log loss evaluation.


CURVE VALIDATION

Each tree count or boosting round curve is fitted using
the main training partition only.

The reserved validation observations are used solely for
scoring the curves.

The featured model is selected from the four 65/35
default and tuned classifier configurations.

Selection uses reserved validation ROC AUC at the actual
reference fitted tree or boosting round count.

No 78/22 curve scores enter the featured model ranking.

Neither outer test set contributes observations to the
65/35 main training or reserved validation partitions.

The selected feature error model is evaluated on the
65/35 outer test after selection has finished.


CROSS CUT EXPOSURE

The individual cuts have disjoint main training,
reserved curve validation and outer test partitions.

However, the cuts overlap with each other.

There are 78 observations shared between 78/22 main
training and the 65/35 outer test.

There are another 22 observations shared between 78/22
reserved curve validation and the 65/35 outer test.

All 169 observations in the 78/22 outer test also
appear in the 65/35 outer test.

The overall cross cut exposure flag is therefore true.

The featured model ranking outer test exposure flag is
false because the ranking uses only the 65/35 main
training and reserved validation observations.

Results from the two cuts are related comparisons
rather than independent experimental replications.


OUTPUTS

The script creates only the figures directory and
results_summary.json beside ml_pipeline.py.

All figures are saved at 300 dots per inch.

Histogram median lines and median legend keys use
charcoal colour 222222 with distinct line styles.

The JSON records the original cell checks, duplicate rows,
actual partition memberships, cross validation fold
memberships and actual row intersections.

It also records all eight model evaluations, fitted
parameters, named importances, predictions, validation
curves and the featured model ranking.

Both cross cut exposure and featured ranking exposure
are reported separately.

Nonfinite numeric values are represented as null.

Empty Age subgroups have undefined error rates.


INTERPRETATION

Glucose and BMI bands are descriptive groups rather than
clinical diagnostic thresholds.

Errors from Age groups with very few observations should
be interpreted cautiously.
