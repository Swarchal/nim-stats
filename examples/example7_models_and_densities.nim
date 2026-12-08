## Generalized linear models, the multivariate normal distribution, and
## distributions estimated from data.
##
## Run with: nim r examples/example7_models_and_densities.nim

import std/[math, strformat]
import num, nimstats

seed(2024)

# Hours studied and whether each of 20 students passed (1) or failed (0).
let hours = toNDArray(
  @[
    0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0,
    4.25, 4.5, 4.75, 5.0, 5.5,
  ]
)
let passed = toNDArray(@[0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])

echo "Logistic regression: log-odds of passing = intercept + slope * hours"
let logistic = logisticRegression(hours, passed)
let logisticSlope = logistic.coefficients[1]
let logisticIntercept = logistic.coefficients[0]
echo &"  slope = {logisticSlope:.3f} (standard error " &
  &"{logistic.standardErrors[1]:.3f}), p = {logistic.pValues[1]:.4f}"
echo &"  each extra hour multiplies the odds of passing by {exp(logisticSlope):.2f}"
for studyHours in [1, 3, 5]:
  let probability =
    1.0 / (1.0 + exp(-(logisticIntercept + logisticSlope * float(studyHours))))
  echo &"  chance of passing with {studyHours} h of study: {probability:.2f}"
echo &"  deviance {logistic.deviance:.2f} against {logistic.nullDeviance:.2f} " &
  &"without predictors; AIC {logistic.aic:.2f}"

echo "\nPoisson regression: support calls per day against days since a release"
let days = toNDArray(@[0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0])
let calls = toNDArray(@[14, 11, 9, 9, 6, 5, 5, 3, 4, 2])
let poisson = poissonRegression(days, calls)
echo &"  each day multiplies the expected calls by {exp(poisson.coefficients[1]):.3f}, " &
  &"p = {poisson.pValues[1]:.2e}"

echo "\nMultivariate normal: height (cm) and weight (kg)"
let mean = toNDArray(@[170.0, 70.0])
let covariance = toNDArray(@[@[64.0, 40.0], @[40.0, 100.0]])
let people = toNDArray(@[@[170.0, 70.0], @[185.0, 90.0], @[160.0, 90.0]])
let densities = multivariateNormalPdf(people, mean, covariance)
for row in 0 ..< 3:
  echo &"  density at ({int(people[row, 0])} cm, {int(people[row, 1])} kg): " &
    &"{densities[row]:.2e}"
let simulated = multivariateNormalSample(10_000, mean, covariance)
echo &"  correlation in 10000 simulated people: " &
  &"{corr(simulated[All, 0], simulated[All, 1]):.3f} (expected 0.5)"

echo "\nEmpirical cdf and kernel density estimate of reaction times (ms)"
let reactionTimes = toNDArray(
  @[312.0, 287.0, 345.0, 298.0, 410.0, 276.0, 330.0, 301.0, 365.0, 290.0, 322.0, 505.0]
)
let cdf = empiricalCdf(reactionTimes)
echo &"  fraction at or below 300 ms: {cdf.evaluate(300.0):.3f}"
echo &"  fraction above 400 ms:       {cdf.survival(400.0):.3f}"
let density = gaussianKde(reactionTimes)
echo &"  bandwidth: {density.kernelStandardDeviation:.1f} ms (Scott's rule)"
for time in [250, 300, 350, 400, 450, 500]:
  echo &"  estimated density at {time} ms: {density.evaluate(float(time)):.5f}"
echo &"  estimated probability between 280 and 340 ms: " &
  &"{density.integrateBetween(280.0, 340.0):.3f}"
