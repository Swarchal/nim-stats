## Confidence intervals for means, differences in means and correlations.
##
## Each interval matches the `confidence_interval()` method of the
## corresponding scipy test result. `confidenceLevel` is the coverage, such
## as 0.95 for a 95% interval. The `alternative` parameter makes a one-sided
## interval, the same way scipy does:
## - `twoSided`: both bounds are finite (the default)
## - `less`: the lower bound is `-Inf` (or -1 for a correlation)
## - `greater`: the upper bound is `Inf` (or 1 for a correlation)
##
## ```nim
## let interval = meanConfidenceInterval(sample, confidenceLevel = 0.99)
## echo interval.lower, " ", interval.upper
## ```
##
## A NaN in the input makes both bounds NaN. Invalid input, such as too few
## values or a confidence level outside (0, 1), raises a `ValueError`.

import std/math
import num
import ./[alternative, distributions, validation]

export Alternative

type ConfidenceInterval* = object
  ## Both bounds start as NaN, so input with a NaN gives the default result.
  lower*: float = NaN
  upper*: float = NaN

proc requireConfidenceLevel(confidenceLevel: float, procName: string) =
  # Written so that a NaN confidence level also fails the check.
  if not (confidenceLevel > 0.0 and confidenceLevel < 1.0):
    raise newException(
      ValueError, procName & " requires a confidence level between 0 and 1"
    )

proc tInterval(
    estimate, standardError, degreesOfFreedom, confidenceLevel: float,
    alternative: Alternative,
): ConfidenceInterval =
  ## The interval estimate ± t quantile * standard error.
  case alternative
  of twoSided:
    let margin =
      studentTQuantile((1.0 + confidenceLevel) / 2.0, degreesOfFreedom) * standardError
    result.lower = estimate - margin
    result.upper = estimate + margin
  of less:
    result.lower = -Inf
    result.upper =
      estimate + studentTQuantile(confidenceLevel, degreesOfFreedom) * standardError
  of greater:
    result.lower =
      estimate - studentTQuantile(confidenceLevel, degreesOfFreedom) * standardError
    result.upper = Inf

proc meanIntervalFromSample[T: SomeNumber](
    sample: NDArray[T],
    confidenceLevel: float,
    alternative: Alternative,
    procName: string,
): ConfidenceInterval =
  ## Shared by `meanConfidenceInterval` and
  ## `pairedMeanDifferenceConfidenceInterval` so that each reports errors
  ## under its own name.
  requireConfidenceLevel(confidenceLevel, procName)
  requireAtLeast(sample, 2, procName)
  if hasNaN(sample):
    return ConfidenceInterval()
  let sampleSize = float(sample.size)
  let standardError = std(sample, ddof = 1) / sqrt(sampleSize)
  result = tInterval(
    mean(sample), standardError, sampleSize - 1.0, confidenceLevel, alternative
  )

proc meanConfidenceInterval*[T: SomeNumber](
    sample: NDArray[T], confidenceLevel = 0.95, alternative = twoSided
): ConfidenceInterval =
  ## The t-based confidence interval for the population mean of `sample`.
  ## Matches `scipy.stats.ttest_1samp(sample, 0).confidence_interval()`.
  result = meanIntervalFromSample(
    sample, confidenceLevel, alternative, "meanConfidenceInterval"
  )

proc meanDifferenceConfidenceInterval*[T: SomeNumber](
    first, second: NDArray[T],
    equalVariance = false,
    confidenceLevel = 0.95,
    alternative = twoSided,
): ConfidenceInterval =
  ## The confidence interval for `mean(first) - mean(second)` from two
  ## independent samples. By default it uses Welch's standard error and
  ## degrees of freedom; `equalVariance = true` pools the variances as in
  ## Student's t-test. Matches `scipy.stats.ttest_ind(first, second,
  ## equal_var=equalVariance).confidence_interval()`.
  let procName = "meanDifferenceConfidenceInterval"
  requireConfidenceLevel(confidenceLevel, procName)
  requireAtLeast(first, 2, procName)
  requireAtLeast(second, 2, procName)
  if hasNaN(first) or hasNaN(second):
    return ConfidenceInterval()
  let firstSize = float(first.size)
  let secondSize = float(second.size)
  let firstVariance = variance(first, ddof = 1)
  let secondVariance = variance(second, ddof = 1)

  var standardError: float
  var degreesOfFreedom: float
  if equalVariance:
    degreesOfFreedom = firstSize + secondSize - 2.0
    let pooledVariance =
      ((firstSize - 1.0) * firstVariance + (secondSize - 1.0) * secondVariance) /
      degreesOfFreedom
    standardError = sqrt(pooledVariance * (1.0 / firstSize + 1.0 / secondSize))
  else:
    let firstVarianceOfMean = firstVariance / firstSize
    let secondVarianceOfMean = secondVariance / secondSize
    standardError = sqrt(firstVarianceOfMean + secondVarianceOfMean)
    # Welch–Satterthwaite approximation of the degrees of freedom.
    degreesOfFreedom =
      pow(firstVarianceOfMean + secondVarianceOfMean, 2.0) / (
        pow(firstVarianceOfMean, 2.0) / (firstSize - 1.0) +
        pow(secondVarianceOfMean, 2.0) / (secondSize - 1.0)
      )
  if standardError == 0.0:
    raise newException(
      ValueError, procName & " is undefined when both samples are constant"
    )
  result = tInterval(
    mean(first) - mean(second),
    standardError,
    degreesOfFreedom,
    confidenceLevel,
    alternative,
  )

proc pairedMeanDifferenceConfidenceInterval*[T: SomeNumber](
    before, after: NDArray[T], confidenceLevel = 0.95, alternative = twoSided
): ConfidenceInterval =
  ## The confidence interval for the mean of the paired differences
  ## `before - after`. Matches `scipy.stats.ttest_rel(before,
  ## after).confidence_interval()`.
  let procName = "pairedMeanDifferenceConfidenceInterval"
  if before.shape != after.shape:
    raise newException(
      ValueError, procName & " requires before and after of the same shape"
    )
  let differences = before.astype(float) - after.astype(float)
  result = meanIntervalFromSample(differences, confidenceLevel, alternative, procName)

proc pearsonConfidenceInterval*[T: SomeNumber](
    x, y: NDArray[T], confidenceLevel = 0.95, alternative = twoSided
): ConfidenceInterval =
  ## The confidence interval for the Pearson correlation between `x` and
  ## `y`, using the Fisher z transform: arctanh(r) is close to normal with
  ## standard error 1 / sqrt(n - 3). Matches `scipy.stats.pearsonr(x,
  ## y).confidence_interval()`. With exactly 3 pairs the interval is the
  ## whole range from -1 to 1. A constant input gives a NaN interval.
  let procName = "pearsonConfidenceInterval"
  requireConfidenceLevel(confidenceLevel, procName)
  requirePairedValues(x, y, 3, procName)
  if hasNaN(x) or hasNaN(y):
    return ConfidenceInterval()
  let coefficient = corr(x, y)
  let fisherZ = arctanh(coefficient)
  let standardError = 1.0 / sqrt(float(x.size) - 3.0)
  case alternative
  of twoSided:
    let margin = normalQuantile((1.0 + confidenceLevel) / 2.0) * standardError
    result.lower = tanh(fisherZ - margin)
    result.upper = tanh(fisherZ + margin)
  of less:
    result.lower = -1.0
    result.upper = tanh(fisherZ + normalQuantile(confidenceLevel) * standardError)
  of greater:
    result.lower = tanh(fisherZ - normalQuantile(confidenceLevel) * standardError)
    result.upper = 1.0
