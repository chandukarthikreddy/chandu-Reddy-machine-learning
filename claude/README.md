MLNN diabetes model comparison

What this does
Reads the MLNN workbook, checks the raw cells, drops exact copies and checks the class totals against the reported positive rate of 0.349. Two stratified cuts (78/22 and 65/35, seed 709) are built. A random forest and an XGBoost model are fitted on each cut, once untuned and once grid searched with five shuffled stratified folds and one worker. Both classes weigh the same everywhere and nothing is resampled.
Every fit runs inside one pipeline. Invalid readings are masked, isna flags are taken, then a Ridge based iterative imputer and a robust scaler are fitted on the fit rows only. The flags are appended unscaled.

Folder layout
ml_pipeline.py
data/ holds the workbook (a data folder one level above the script also works)
figures/ is created next to the script
results_summary.json is written next to the script

How to run
python3 ml_pipeline.py

The shared validation rows
The two training parts overlap in 499 rows, the smaller training portion. A stratified 25 percent holdout of those rows (125 rows, seed 709) is the shared validation set. The curves validate on it. It is left out of both cuts' main fits, out of every grid search fold and out of the error example. After the exclusion the 78/22 cut fits on 474 rows and the 65/35 cut fits on 374 rows, and the test rows of both cuts are unchanged. The 374 rows left in the smaller training portion form the error example set, with its own five folds.
Row IDs are in results_summary.json under meta.shared_validation_rows (dataframe index and Excel row numbers). Fit rows, test rows and the validation rows of every grid fold are listed under meta.cuts, and the error example folds sit under error_example. The script stops with an error if any shared validation row appears in a fit set, a fold, a test set or the error example. The counts of such rows are stored as well and are all zero.
Exploration charts, the Kendall map, the glucose and BMI chart and the age band cut points still use all 499 rows of the smaller training portion. They never feed a fit.

Masked age results
For every grid searched model and each cut, the JSON lists every age band with n, the error count and the error rate, under age_error_results. The masked age group holds ages below 18 or above 100 together with truly missing ages. When a group is empty in a cut, its error rate is null and the chart draws no bar for it. The count labels sit in one row at the top of each panel, clear of the dotted line for the overall test error.

Following the two impossible ages through the splits
Both rows survive the removal of exact copies, since the copies dropped are spreadsheet records 771 to 778. In every fit the age is set to missing, the age flag is 1 and the imputer fills the value from the other columns. The imputer and scaler are fitted on the fit rows of that cut only.
Spreadsheet record 15 has age 500 and outcome Neg. It is a fit row in both cuts, and neither cut puts it in the test rows. It sits in the smaller training portion and is on the fit side of the curve split, so it is not one of the shared validation rows. It is also one of the 374 error example rows. In each grid search it is in the validation part of exactly one of the five folds and in the training part of the other four.
Spreadsheet record 91 has age minus 25 and outcome 1. In the 78/22 cut it is a fit row, in the validation part of one fold and in the training part of the other four. In the 65/35 cut it is a test row. It is never used to fit the imputer, the scaler or a model there. It is not in the smaller training portion, so it plays no part in the curves, the exploration charts or the error example. As the only masked age test row, it makes up the missing age group of the 65/35 cut, with n of 1 and one error for the featured XGBoost model. In the 78/22 cut that group is empty, so its rate is null and it has no bar.
The same trace is stored in results_summary.json under meta.impossible_age_rows.

Output
Sixteen PNG figures at print resolution in greys. The ten scores are printed for every fit in a fixed order: ROC AUC, specificity, accuracy, balanced accuracy, precision, recall, F1, average precision, Matthews correlation, log loss. They are stored in the same order in the JSON, followed by confusion counts, named importances, preprocessing settings, grid search details and every fitted setting with a description.
Every message printed by the script shows paths relative to the script folder.
The run takes about one minute on two cores.
