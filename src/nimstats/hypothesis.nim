## Hypothesis tests.
##
## Each test returns the test statistic and its p-value. Where a test can be
## one-sided, the `alternative` parameter chooses the alternative
## hypothesis:
## - `twoSided`: the effect could go in either direction (the default)
## - `less`: the first sample's value is lower (for example a smaller mean)
## - `greater`: the first sample's value is higher
##
## ```nim
## let outcome = independentTTest(control, treated, alternative = less)
## echo outcome.statistic, " ", outcome.pValue
## ```
##
## A NaN in the input makes the statistic and p-value NaN. Invalid input,
## such as too few values, raises a `ValueError`.

import std/[math, tables]
import num
import ./[correlation, descriptive, distributions, validation]

type
  Alternative* = enum
    twoSided
    less
    greater

  HypothesisTestResult* = object
    ## Every field starts as NaN, so a test that finds NaN in its input can
    ## return the default result, and tests without degrees of freedom leave
    ## that field as NaN.
    statistic*: float = NaN ## t, U, chi-squared or correlation coefficient
    pValue*: float = NaN
    degreesOfFreedom*: float = NaN

  AnovaResult* = object
    statistic*: float = NaN ## the F statistic
    pValue*: float = NaN
    betweenGroupsDegreesOfFreedom*: float = NaN
    withinGroupsDegreesOfFreedom*: float = NaN

# ---------------------------------------------------------------------------
# p-values from test statistics
# ---------------------------------------------------------------------------

proc pValueFromT(tStatistic, degreesOfFreedom: float, alternative: Alternative): float =
  case alternative
  of twoSided:
    result = 2.0 * studentTSurvival(abs(tStatistic), degreesOfFreedom)
  of less:
    result = studentTCdf(tStatistic, degreesOfFreedom)
  of greater:
    result = studentTSurvival(tStatistic, degreesOfFreedom)
  # Doubling can push a two-sided p-value past 1. clamp, unlike min, keeps NaN.
  result = clamp(result, 0.0, 1.0)

# ---------------------------------------------------------------------------
# t-tests
# ---------------------------------------------------------------------------

proc tTestOfMean[T: SomeNumber](
    sample: NDArray[T],
    populationMean: float,
    alternative: Alternative,
    procName: string,
): HypothesisTestResult =
  ## The one-sample t-test, shared by `oneSampleTTest` and `pairedTTest` so
  ## that each reports errors under its own name.
  requireAtLeast(sample, 2, procName)
  if hasNaN(sample):
    return HypothesisTestResult()
  let sampleSize = float(sample.size)
  let standardError = std(sample, ddof = 1) / sqrt(sampleSize)
  if standardError == 0.0:
    raise newException(ValueError, procName & " is undefined when all values are equal")
  result.statistic = (mean(sample) - populationMean) / standardError
  result.degreesOfFreedom = sampleSize - 1.0
  result.pValue = pValueFromT(result.statistic, result.degreesOfFreedom, alternative)

proc oneSampleTTest*[T: SomeNumber](
    sample: NDArray[T], populationMean: float, alternative = twoSided
): HypothesisTestResult =
  ## Tests whether the mean of `sample` differs from `populationMean`.
  ## Matches `scipy.stats.ttest_1samp`.
  result = tTestOfMean(sample, populationMean, alternative, "oneSampleTTest")

proc independentTTest*[T: SomeNumber](
    first, second: NDArray[T], equalVariance = false, alternative = twoSided
): HypothesisTestResult =
  ## Tests whether two independent samples have different means.
  ##
  ## By default this is Welch's t-test, which does not assume the two
  ## samples have the same variance. Pass `equalVariance = true` for
  ## Student's t-test, which pools the variances. Matches
  ## `scipy.stats.ttest_ind`.
  requireAtLeast(first, 2, "independentTTest")
  requireAtLeast(second, 2, "independentTTest")
  if hasNaN(first) or hasNaN(second):
    return HypothesisTestResult()
  let firstSize = float(first.size)
  let secondSize = float(second.size)
  let firstVariance = variance(first, ddof = 1)
  let secondVariance = variance(second, ddof = 1)

  var standardError: float
  if equalVariance:
    result.degreesOfFreedom = firstSize + secondSize - 2.0
    let pooledVariance =
      ((firstSize - 1.0) * firstVariance + (secondSize - 1.0) * secondVariance) /
      result.degreesOfFreedom
    standardError = sqrt(pooledVariance * (1.0 / firstSize + 1.0 / secondSize))
  else:
    let firstVarianceOfMean = firstVariance / firstSize
    let secondVarianceOfMean = secondVariance / secondSize
    standardError = sqrt(firstVarianceOfMean + secondVarianceOfMean)
    # Welch–Satterthwaite approximation of the degrees of freedom.
    result.degreesOfFreedom =
      pow(firstVarianceOfMean + secondVarianceOfMean, 2.0) / (
        pow(firstVarianceOfMean, 2.0) / (firstSize - 1.0) +
        pow(secondVarianceOfMean, 2.0) / (secondSize - 1.0)
      )

  if standardError == 0.0:
    raise newException(
      ValueError, "independentTTest is undefined when both samples are constant"
    )
  result.statistic = (mean(first) - mean(second)) / standardError
  result.pValue = pValueFromT(result.statistic, result.degreesOfFreedom, alternative)

proc pairedTTest*[T: SomeNumber](
    before, after: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether the mean difference between paired measurements, such as
  ## the same subjects measured twice, is zero. The differences are
  ## `before - after`. Matches `scipy.stats.ttest_rel`.
  if before.shape != after.shape:
    raise newException(
      ValueError, "pairedTTest requires before and after of the same shape"
    )
  let differences = before.astype(float) - after.astype(float)
  result = tTestOfMean(differences, 0.0, alternative, "pairedTTest")

# ---------------------------------------------------------------------------
# Chi-squared tests
# ---------------------------------------------------------------------------

proc chiSquaredGoodnessOfFit*[T: SomeNumber](
    observed: NDArray[T], expected: NDArray[float]
): HypothesisTestResult =
  ## Tests whether observed counts in each category match the expected
  ## counts. Both must have the same total. Matches `scipy.stats.chisquare`.
  requireAtLeast(observed, 2, "chiSquaredGoodnessOfFit")
  if observed.shape != expected.shape:
    raise newException(ValueError, "observed and expected must have the same shape")
  if hasNaN(observed) or hasNaN(expected):
    return HypothesisTestResult()
  let observedTotal = float(sum(observed))
  let expectedTotal = sum(expected)
  if abs(observedTotal - expectedTotal) > 1e-8 * max(observedTotal, expectedTotal):
    raise newException(ValueError, "observed and expected must have the same total")
  let observedCounts = observed.toSeq()
  let expectedCounts = expected.toSeq()
  var statistic = 0.0
  for index in 0 ..< observedCounts.len:
    if expectedCounts[index] <= 0.0:
      raise newException(ValueError, "expected counts must be positive")
    let difference = float(observedCounts[index]) - expectedCounts[index]
    statistic += difference * difference / expectedCounts[index]
  result.statistic = statistic
  result.degreesOfFreedom = float(observedCounts.len - 1)
  result.pValue = chiSquaredSurvival(statistic, result.degreesOfFreedom)

proc chiSquaredGoodnessOfFit*[T: SomeNumber](
    observed: NDArray[T]
): HypothesisTestResult =
  ## Tests whether observed counts are spread equally across categories.
  let equalShare = float(sum(observed)) / float(observed.size)
  result = chiSquaredGoodnessOfFit(observed, full(observed.shape, equalShare))

proc expectedFrequencies*[T: SomeNumber](table: NDArray[T]): NDArray[float] =
  ## Returns the counts expected in each cell of a 2-d contingency table if
  ## rows and columns were independent: row total * column total / total.
  if table.ndim != 2:
    raise newException(ValueError, "a contingency table must be 2-d")
  let counts = table.astype(float)
  let total = sum(counts)
  if not (total > 0.0):
    raise newException(ValueError, "a contingency table must have a positive total")
  let rowTotals = sum(counts, axis = 1, keepDims = true)
  let columnTotals = sum(counts, axis = 0, keepDims = true)
  result = rowTotals * columnTotals / total

proc chiSquaredIndependence*[T: SomeNumber](
    table: NDArray[T], yatesCorrection = true
): HypothesisTestResult =
  ## Tests whether the rows and columns of a 2-d contingency table are
  ## independent. For a 2x2 table Yates' continuity correction is applied
  ## by default, moving each observed count 0.5 towards its expected count.
  ## Matches `scipy.stats.chi2_contingency`.
  if table.ndim != 2 or table.shape[0] < 2 or table.shape[1] < 2:
    raise newException(
      ValueError, "a contingency table must be 2-d with at least 2 rows and columns"
    )
  if hasNaN(table):
    return HypothesisTestResult()
  let expected = expectedFrequencies(table)
  # Written so that a NaN expected count also fails the check.
  if not (min(expected) > 0.0):
    raise newException(
      ValueError, "every row and column of the table must have a positive total"
    )
  let degreesOfFreedom = float((table.shape[0] - 1) * (table.shape[1] - 1))
  let applyCorrection = yatesCorrection and degreesOfFreedom == 1.0
  var statistic = 0.0
  for row in 0 ..< table.shape[0]:
    for column in 0 ..< table.shape[1]:
      let expectedCount = expected[row, column]
      var difference = abs(float(table[row, column]) - expectedCount)
      if applyCorrection:
        difference = max(difference - 0.5, 0.0)
      statistic += difference * difference / expectedCount
  result.statistic = statistic
  result.degreesOfFreedom = degreesOfFreedom
  result.pValue = chiSquaredSurvival(statistic, degreesOfFreedom)

# ---------------------------------------------------------------------------
# Mann-Whitney U test
# ---------------------------------------------------------------------------

proc mannWhitneyU*[T: SomeNumber](
    first, second: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether values from one sample tend to be larger than values from
  ## the other, without assuming normality. The statistic is U for `first`.
  ##
  ## The p-value uses the normal approximation with tie and continuity
  ## corrections, matching `scipy.stats.mannwhitneyu(method="asymptotic")`.
  ## It is less accurate for very small samples.
  requireAtLeast(first, 1, "mannWhitneyU")
  requireAtLeast(second, 1, "mannWhitneyU")
  if hasNaN(first) or hasNaN(second):
    return HypothesisTestResult()
  let firstSize = float(first.size)
  let secondSize = float(second.size)
  let totalSize = firstSize + secondSize

  # Rank both samples together, then add up the ranks of the first sample.
  let combined = concat([first.ravel(), second.ravel()])
  let ranks = rankData(combined)
  let firstRankSum = sum(ranks[0 ..< first.size])
  let firstU = firstRankSum - firstSize * (firstSize + 1.0) / 2.0
  let secondU = firstSize * secondSize - firstU
  result.statistic = firstU

  # Tied values reduce the variance of U.
  var tieCounts = initCountTable[T]()
  for value in combined:
    tieCounts.inc(value)
  var tieAdjustment = 0.0
  for count in tieCounts.values:
    # Computed in floating point, as count cubed can overflow an int.
    let tieCount = float(count)
    tieAdjustment += tieCount * tieCount * tieCount - tieCount
  let meanU = firstSize * secondSize / 2.0
  let standardDeviationU = sqrt(
    firstSize * secondSize / 12.0 *
      ((totalSize + 1.0) - tieAdjustment / (totalSize * (totalSize - 1.0)))
  )
  if standardDeviationU == 0.0:
    raise
      newException(ValueError, "mannWhitneyU is undefined when all values are equal")

  var testedU: float
  case alternative
  of twoSided:
    testedU = max(firstU, secondU)
  of less:
    testedU = secondU
  of greater:
    testedU = firstU
  # Subtracting 0.5 is the continuity correction.
  let zScore = (testedU - meanU - 0.5) / standardDeviationU
  result.pValue = normalSurvival(zScore)
  if alternative == twoSided:
    result.pValue *= 2.0
  result.pValue = clamp(result.pValue, 0.0, 1.0)

# ---------------------------------------------------------------------------
# One-way ANOVA
# ---------------------------------------------------------------------------

proc oneWayAnova*[T: SomeNumber](groups: openArray[NDArray[T]]): AnovaResult =
  ## Tests whether two or more groups have the same mean, assuming the
  ## groups are normally distributed with equal variances. Matches
  ## `scipy.stats.f_oneway`.
  if groups.len < 2:
    raise newException(ValueError, "oneWayAnova requires at least two groups")
  var totalSize = 0
  var grandTotal = 0.0
  for group in groups:
    requireAtLeast(group, 1, "oneWayAnova")
    if hasNaN(group):
      return AnovaResult()
    totalSize += group.size
    grandTotal += float(sum(group))
  if totalSize <= groups.len:
    raise newException(ValueError, "oneWayAnova requires more values than groups")
  let grandMean = grandTotal / float(totalSize)

  var betweenGroupsSumOfSquares = 0.0
  var withinGroupsSumOfSquares = 0.0
  for group in groups:
    let groupMean = mean(group)
    betweenGroupsSumOfSquares += float(group.size) * pow(groupMean - grandMean, 2.0)
    # The population variance is the mean squared deviation from groupMean.
    withinGroupsSumOfSquares += variance(group) * float(group.size)
  if withinGroupsSumOfSquares == 0.0:
    raise
      newException(ValueError, "oneWayAnova is undefined when every group is constant")

  result.betweenGroupsDegreesOfFreedom = float(groups.len - 1)
  result.withinGroupsDegreesOfFreedom = float(totalSize - groups.len)
  let betweenGroupsMeanSquare =
    betweenGroupsSumOfSquares / result.betweenGroupsDegreesOfFreedom
  let withinGroupsMeanSquare =
    withinGroupsSumOfSquares / result.withinGroupsDegreesOfFreedom
  result.statistic = betweenGroupsMeanSquare / withinGroupsMeanSquare
  result.pValue = fSurvival(
    result.statistic, result.betweenGroupsDegreesOfFreedom,
    result.withinGroupsDegreesOfFreedom,
  )

# ---------------------------------------------------------------------------
# Correlation tests
# ---------------------------------------------------------------------------

proc correlationTestResult(
    coefficient: float, sampleSize: int, alternative: Alternative
): HypothesisTestResult =
  ## Tests a correlation coefficient against zero using the t distribution
  ## with n - 2 degrees of freedom.
  # Rounding can push a perfect correlation slightly past 1, which would
  # make the square root below NaN.
  let clampedCoefficient = clamp(coefficient, -1.0, 1.0)
  result.statistic = clampedCoefficient
  result.degreesOfFreedom = float(sampleSize - 2)
  let tStatistic =
    clampedCoefficient *
    sqrt(result.degreesOfFreedom / (1.0 - clampedCoefficient * clampedCoefficient))
  result.pValue = pValueFromT(tStatistic, result.degreesOfFreedom, alternative)

proc pearsonTest*[T: SomeNumber](
    x, y: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether the Pearson correlation between `x` and `y` is zero. The
  ## statistic is the correlation coefficient. Matches
  ## `scipy.stats.pearsonr`.
  requirePairedValues(x, y, 3, "pearsonTest")
  if hasNaN(x) or hasNaN(y):
    return HypothesisTestResult()
  result = correlationTestResult(corr(x, y), x.size, alternative)

proc spearmanTest*[T: SomeNumber](
    x, y: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether the Spearman rank correlation between `x` and `y` is zero.
  ## The statistic is the correlation coefficient. Matches
  ## `scipy.stats.spearmanr`.
  requirePairedValues(x, y, 3, "spearmanTest")
  if hasNaN(x) or hasNaN(y):
    return HypothesisTestResult()
  result = correlationTestResult(spearmanCorrelation(x, y), x.size, alternative)
