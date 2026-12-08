## Relationships between variables: correlation, simple regression and
## multiple regression.
##
## Run with: nim r examples/example5_correlation_regression.nim

import std/strformat
import num, nimstats

# Hours studied and exam score for 12 students.
let hours = toNDArray(@[2.0, 3.5, 1.0, 5.0, 4.0, 6.5, 3.0, 7.0, 2.5, 5.5, 8.0, 4.5])
let scores =
  toNDArray(@[52.0, 66.0, 49.0, 68.0, 70.0, 77.0, 57.0, 86.0, 61.0, 71.0, 88.0, 64.0])

echo "Correlation"
let pearson = pearsonTest(hours, scores)
let interval = pearsonConfidenceInterval(hours, scores)
echo &"  Pearson r  = {pearson.statistic:.3f}, p = {pearson.pValue:.2e}, " &
  &"95% CI ({interval.lower:.3f}, {interval.upper:.3f})"
let spearman = spearmanTest(hours, scores)
echo &"  Spearman   = {spearman.statistic:.3f}, p = {spearman.pValue:.2e}"
let kendall = kendallTauTest(hours, scores)
echo &"  Kendall    = {kendall.statistic:.3f}, p = {kendall.pValue:.2e}"

echo "\nSimple linear regression: score = intercept + slope * hours"
let fit = linearRegression(hours, scores)
echo &"  slope     = {fit.slope:.3f} (standard error {fit.slopeStandardError:.3f})"
echo &"  intercept = {fit.intercept:.3f} (standard error {fit.interceptStandardError:.3f})"
echo &"  R squared = {fit.rValue * fit.rValue:.3f}, p = {fit.pValue:.2e}"
echo &"  predicted score after 6 hours: {fit.intercept + fit.slope * 6.0:.1f}"

echo "\nMultiple regression: add hours of sleep as a second predictor"
let sleep = toNDArray(@[6.0, 7.5, 5.0, 8.0, 6.5, 7.0, 7.5, 8.5, 5.5, 6.0, 8.0, 7.0])
# One row per student, one column per predictor.
var predictorRows: seq[float]
for student in 0 ..< hours.size:
  predictorRows.add(hours[student])
  predictorRows.add(sleep[student])
let predictors = toNDArray(predictorRows).reshape(hours.size, 2)
let model = ordinaryLeastSquares(predictors, scores)
let coefficients = model.coefficients.toSeq()
let tStatistics = model.tStatistics.toSeq()
let pValues = model.pValues.toSeq()
let names = ["intercept", "hours", "sleep"]
for index, name in names:
  echo &"  {name:<9} = {coefficients[index]:7.3f}, " &
    &"t = {tStatistics[index]:6.2f}, p = {pValues[index]:.2e}"
echo &"  R squared = {model.rSquared:.3f}, adjusted = {model.adjustedRSquared:.3f}"
let newStudents = toNDArray(@[@[6.0, 5.0], @[6.0, 8.0]])
let predictedScores = model.predict(newStudents)
echo &"  predicted score after 6 hours of study and 5 of sleep: {predictedScores[0]:.1f}"
echo &"  predicted score after 6 hours of study and 8 of sleep: {predictedScores[1]:.1f}"
