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

import std/math
import num
import
  ./[
    alternative, correlation, descriptive, distributions, kendallcounts, kolmogorov,
    pvalues, validation,
  ]

export Alternative

type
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
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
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

proc fisherExact*(table: NDArray[int], alternative = twoSided): HypothesisTestResult =
  ## Fisher's exact test of independence for a 2x2 contingency table, exact
  ## even for small counts where `chiSquaredIndependence` is unreliable.
  ## The statistic is the sample odds ratio
  ## `table[0, 0] * table[1, 1] / (table[0, 1] * table[1, 0])`. `less` and
  ## `greater` test for an odds ratio below or above 1. Matches
  ## `scipy.stats.fisher_exact`.
  result = HypothesisTestResult()
  if table.shape != @[2, 2]:
    raise newException(ValueError, "fisherExact requires a 2x2 table")
  if min(table) < 0:
    raise newException(ValueError, "fisherExact requires non-negative counts")
  let
    topLeft = table[0, 0]
    topRight = table[0, 1]
    bottomLeft = table[1, 0]
    bottomRight = table[1, 1]
    firstRowTotal = topLeft + topRight
    secondRowTotal = bottomLeft + bottomRight
    firstColumnTotal = topLeft + bottomLeft
    secondColumnTotal = topRight + bottomRight
  if firstRowTotal == 0 or secondRowTotal == 0 or firstColumnTotal == 0 or
      secondColumnTotal == 0:
    result.pValue = 1.0
    return
  if bottomLeft > 0 and topRight > 0:
    result.statistic =
      float(topLeft) * float(bottomRight) / (float(bottomLeft) * float(topRight))
  else:
    result.statistic = Inf

  # With the margins fixed, the top-left count follows a hypergeometric
  # distribution: firstColumnTotal draws from a population of
  # total values, firstRowTotal of which are successes.
  let total = firstRowTotal + secondRowTotal
  case alternative
  of less:
    result.pValue = hypergeometricCdf(topLeft, total, firstRowTotal, firstColumnTotal)
  of greater:
    result.pValue = hypergeometricCdf(topRight, total, firstRowTotal, secondColumnTotal)
  of twoSided:
    # Add up every table at least as unlikely as the observed one. The
    # small tolerance stops rounding from excluding tables that are equally
    # likely.
    const relativeTolerance = 1e-14
    let observedProbability =
      hypergeometricPmf(topLeft, total, firstRowTotal, firstColumnTotal)
    let mostLikelyCount = (firstColumnTotal + 1) * (firstRowTotal + 1) div (total + 2)
    let largestProbability =
      hypergeometricPmf(mostLikelyCount, total, firstRowTotal, firstColumnTotal)
    if abs(observedProbability - largestProbability) /
        max(observedProbability, largestProbability) <= relativeTolerance:
      result.pValue = 1.0
      return
    let smallestCount = max(0, firstColumnTotal - secondRowTotal)
    let largestCount = min(firstRowTotal, firstColumnTotal)
    var pValue = 0.0
    for count in smallestCount .. largestCount:
      let probability = hypergeometricPmf(count, total, firstRowTotal, firstColumnTotal)
      if probability <= observedProbability * (1.0 + relativeTolerance):
        pValue += probability
    result.pValue = min(pValue, 1.0)

# ---------------------------------------------------------------------------
# Mann-Whitney U test
# ---------------------------------------------------------------------------

proc tieAdjustmentSum[T](values: NDArray[T]): float =
  ## Returns the sum of t^3 - t over each group of t tied values, the term
  ## that rank tests use to correct for ties. Zero when there are no ties.
  for count in uniqueCounts(values).counts:
    # Computed in floating point, as count cubed can overflow an int.
    let tieCount = float(count)
    result += tieCount * tieCount * tieCount - tieCount

proc mannWhitneyLowerTailCounts(firstSize, secondSize, largestU: int): seq[float] =
  ## The number of orderings of the two samples giving each U from 0 to
  ## `largestU`, assuming no ties. These are the coefficients of the Gaussian
  ## binomial coefficient, built up as the product over i = 1 .. firstSize of
  ## (1 - q^(secondSize + i)) / (1 - q^i), truncated after `largestU`.
  ## Only the low end of the distribution is needed, where the counts are
  ## small whole numbers and so exact.
  result = newSeq[float](largestU + 1)
  result[0] = 1.0
  for step in 1 .. firstSize:
    # Multiply by (1 - q^(secondSize + step)), from the top down.
    let multiplierPower = secondSize + step
    for power in countdown(largestU, multiplierPower):
      result[power] -= result[power - multiplierPower]
    # Divide by (1 - q^step), which is a running sum with stride step.
    for power in step .. largestU:
      result[power] += result[power - step]

proc mannWhitneyExactSurvival(observedU, firstSize, secondSize: int): float =
  ## The exact probability that U is at least `observedU` when there are no
  ## ties. Each of the C(n1 + n2, n1) orderings is equally likely.
  var orderingCount = 1.0
  for index in 1 .. firstSize:
    orderingCount = orderingCount * float(secondSize + index) / float(index)
  let largestPossibleU = firstSize * secondSize
  # U is symmetric about its mean, so P(U >= u) = P(U <= n1 n2 - u). Sum
  # whichever tail is shorter.
  let mirroredU = largestPossibleU - observedU
  if mirroredU < observedU:
    let counts = mannWhitneyLowerTailCounts(firstSize, secondSize, mirroredU)
    result = sum(counts) / orderingCount
  elif observedU <= 0:
    result = 1.0
  else:
    let counts = mannWhitneyLowerTailCounts(firstSize, secondSize, observedU - 1)
    result = 1.0 - sum(counts) / orderingCount

proc mannWhitneyU*[T: SomeNumber](
    first, second: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether values from one sample tend to be larger than values from
  ## the other, without assuming normality. The statistic is U for `first`.
  ##
  ## Matches `scipy.stats.mannwhitneyu`, including how it chooses the
  ## p-value method: exact when either sample has at most 8 values and there
  ## are no ties, and otherwise the normal approximation with tie and
  ## continuity corrections.
  result = HypothesisTestResult()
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
  let tieAdjustment = tieAdjustmentSum(combined)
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

  if min(first.size, second.size) <= 8 and tieAdjustment == 0.0:
    # Without ties U is a whole number.
    result.pValue = mannWhitneyExactSurvival(int(testedU), first.size, second.size)
    if alternative == twoSided:
      result.pValue *= 2.0
    result.pValue = clamp(result.pValue, 0.0, 1.0)
    return

  # Subtracting 0.5 is the continuity correction.
  let zScore = (testedU - meanU - 0.5) / standardDeviationU
  result.pValue = normalSurvival(zScore)
  if alternative == twoSided:
    result.pValue *= 2.0
  result.pValue = clamp(result.pValue, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Wilcoxon signed-rank test
# ---------------------------------------------------------------------------

proc signedRankSumProbabilities(doubledRanks: seq[int]): seq[float] =
  ## The exact distribution of the positive rank sum: element s is the
  ## probability that the ranks given a positive sign add up to s / 2. Each
  ## of the 2^n sign patterns is equally likely, so this counts the subsets
  ## of ranks with each sum. Ranks are doubled so that average ranks of
  ## ties, such as 2.5, are whole numbers too.
  var largestSum = 0
  for doubledRank in doubledRanks:
    largestSum += doubledRank
  var subsetCounts = newSeq[float](largestSum + 1)
  subsetCounts[0] = 1.0
  for doubledRank in doubledRanks:
    # Walk downwards so that each rank is used at most once per subset.
    for rankSum in countdown(largestSum, doubledRank):
      subsetCounts[rankSum] += subsetCounts[rankSum - doubledRank]
  let patternCount = pow(2.0, float(doubledRanks.len))
  result = newSeq[float](largestSum + 1)
  for rankSum in 0 .. largestSum:
    result[rankSum] = subsetCounts[rankSum] / patternCount

proc wilcoxonSignedRank*[T: SomeNumber](
    differences: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether `differences` are centred on zero, without assuming they
  ## are normally distributed: the rank-based alternative to a one-sample or
  ## paired t-test.
  ##
  ## Zero differences are dropped. The statistic is the sum of the ranks of
  ## the positive differences, or for `twoSided` the smaller of the positive
  ## and negative rank sums. Matches `scipy.stats.wilcoxon`, including how it
  ## chooses the p-value method:
  ## - exact for up to 50 differences without ties or zeros
  ## - exact over every sign pattern for up to 13 differences otherwise
  ## - the normal approximation with a tie correction for anything larger
  result = HypothesisTestResult()
  requireAtLeast(differences, 1, "wilcoxonSignedRank")
  if hasNaN(differences):
    return HypothesisTestResult()
  var nonZeroDifferences: seq[float]
  for difference in differences:
    if difference != 0:
      nonZeroDifferences.add(float(difference))
  if nonZeroDifferences.len == 0:
    raise newException(
      ValueError, "wilcoxonSignedRank is undefined when every difference is zero"
    )
  let sampleSize = nonZeroDifferences.len
  let absoluteDifferences = abs(toNDArray(nonZeroDifferences))
  let ranks = rankData(absoluteDifferences).toSeq()
  var positiveRankSum = 0.0
  for index in 0 ..< sampleSize:
    if nonZeroDifferences[index] > 0.0:
      positiveRankSum += ranks[index]
  let totalRankSum = float(sampleSize * (sampleSize + 1)) / 2.0
  let negativeRankSum = totalRankSum - positiveRankSum
  if alternative == twoSided:
    result.statistic = min(positiveRankSum, negativeRankSum)
  else:
    result.statistic = positiveRankSum

  let tieAdjustment = tieAdjustmentSum(absoluteDifferences)
  let hasTiesOrZeros = tieAdjustment > 0.0 or sampleSize < differences.size
  if differences.size <= 13 or (differences.size <= 50 and not hasTiesOrZeros):
    var doubledRanks = newSeq[int](sampleSize)
    for index in 0 ..< sampleSize:
      doubledRanks[index] = int(2.0 * ranks[index])
    let probabilities = signedRankSumProbabilities(doubledRanks)
    let observedSum = int(2.0 * positiveRankSum)
    var probabilityAtOrBelow = 0.0
    for rankSum in 0 .. observedSum:
      probabilityAtOrBelow += probabilities[rankSum]
    var probabilityAtOrAbove = 0.0
    for rankSum in observedSum .. probabilities.high:
      probabilityAtOrAbove += probabilities[rankSum]
    case alternative
    of twoSided:
      result.pValue = 2.0 * min(probabilityAtOrBelow, probabilityAtOrAbove)
    of less:
      result.pValue = probabilityAtOrBelow
    of greater:
      result.pValue = probabilityAtOrAbove
  else:
    let size = float(sampleSize)
    let meanRankSum = totalRankSum / 2.0
    let standardDeviationRankSum =
      sqrt(size * (size + 1.0) * (2.0 * size + 1.0) / 24.0 - tieAdjustment / 48.0)
    let zScore = (positiveRankSum - meanRankSum) / standardDeviationRankSum
    case alternative
    of twoSided:
      result.pValue = 2.0 * normalSurvival(abs(zScore))
    of less:
      result.pValue = normalCdf(zScore)
    of greater:
      result.pValue = normalSurvival(zScore)
  result.pValue = clamp(result.pValue, 0.0, 1.0)

proc wilcoxonSignedRank*[T: SomeNumber](
    before, after: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests paired measurements using the differences `before - after`.
  result = HypothesisTestResult()
  if before.shape != after.shape:
    raise newException(
      ValueError, "wilcoxonSignedRank requires before and after of the same shape"
    )
  let differences = before.astype(float) - after.astype(float)
  result = wilcoxonSignedRank(differences, alternative)

# ---------------------------------------------------------------------------
# Kruskal-Wallis H test
# ---------------------------------------------------------------------------

proc kruskalWallis*[T: SomeNumber](
    groups: openArray[NDArray[T]]
): HypothesisTestResult =
  ## Tests whether two or more groups come from the same distribution,
  ## without assuming normality: the rank-based alternative to one-way
  ## ANOVA. The p-value uses the chi-squared approximation with a tie
  ## correction. Matches `scipy.stats.kruskal`.
  result = HypothesisTestResult()
  if groups.len < 2:
    raise newException(ValueError, "kruskalWallis requires at least two groups")
  var flattenedGroups: seq[NDArray[T]]
  for group in groups:
    requireAtLeast(group, 1, "kruskalWallis")
    if hasNaN(group):
      return HypothesisTestResult()
    flattenedGroups.add(group.ravel())

  # Rank all values together, then add up the ranks within each group.
  let combined = concat(flattenedGroups)
  let ranks = rankData(combined)
  let totalSize = float(combined.size)
  var weightedRankSumSquares = 0.0
  var groupStart = 0
  for group in flattenedGroups:
    let groupRankSum = sum(ranks[groupStart ..< groupStart + group.size])
    weightedRankSumSquares += groupRankSum * groupRankSum / float(group.size)
    groupStart += group.size

  let tieCorrection =
    1.0 - tieAdjustmentSum(combined) / (totalSize * totalSize * totalSize - totalSize)
  if tieCorrection == 0.0:
    raise
      newException(ValueError, "kruskalWallis is undefined when all values are equal")
  let uncorrectedStatistic =
    12.0 / (totalSize * (totalSize + 1.0)) * weightedRankSumSquares -
    3.0 * (totalSize + 1.0)
  result.statistic = uncorrectedStatistic / tieCorrection
  result.degreesOfFreedom = float(groups.len - 1)
  result.pValue = chiSquaredSurvival(result.statistic, result.degreesOfFreedom)

# ---------------------------------------------------------------------------
# One-way ANOVA
# ---------------------------------------------------------------------------

proc oneWayAnova*[T: SomeNumber](groups: openArray[NDArray[T]]): AnovaResult =
  ## Tests whether two or more groups have the same mean, assuming the
  ## groups are normally distributed with equal variances. Matches
  ## `scipy.stats.f_oneway`.
  result = AnovaResult()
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
# Tests for equal variances
# ---------------------------------------------------------------------------

type LeveneCenter* = enum
  medianCenter ## the Brown-Forsythe test; robust to non-normal data (the default)
  meanCenter ## Levene's original test

proc leveneTest*[T: SomeNumber](
    groups: openArray[NDArray[T]], center = medianCenter
): AnovaResult =
  ## Tests whether two or more groups have the same variance, without
  ## assuming they are normally distributed. This is a one-way ANOVA on each
  ## value's distance from its group's median (or mean). Matches
  ## `scipy.stats.levene`.
  result = AnovaResult()
  if groups.len < 2:
    raise newException(ValueError, "leveneTest requires at least two groups")
  var distances: seq[NDArray[float]]
  var totalSize = 0
  var largestDistance = 0.0
  for group in groups:
    requireAtLeast(group, 1, "leveneTest")
    if hasNaN(group):
      return AnovaResult()
    var groupCenter: float
    case center
    of medianCenter:
      groupCenter = median(group)
    of meanCenter:
      groupCenter = mean(group)
    let groupDistances = abs(group.astype(float) - groupCenter)
    totalSize += group.size
    largestDistance = max(largestDistance, max(groupDistances))
    distances.add(groupDistances)
  if totalSize <= groups.len:
    raise newException(ValueError, "leveneTest requires more values than groups")
  if largestDistance == 0.0:
    raise
      newException(ValueError, "leveneTest is undefined when every group is constant")
  result = oneWayAnova(distances)

proc bartlettTest*[T: SomeNumber](groups: openArray[NDArray[T]]): HypothesisTestResult =
  ## Tests whether two or more groups have the same variance, assuming they
  ## are normally distributed. More powerful than `leveneTest` for normal
  ## data, but sensitive to departures from normality. Matches
  ## `scipy.stats.bartlett`.
  result = HypothesisTestResult()
  if groups.len < 2:
    raise newException(ValueError, "bartlettTest requires at least two groups")
  var totalSize = 0.0
  var pooledSumOfSquares = 0.0
  var sumOfLogVariances = 0.0
  var sumOfReciprocalDegrees = 0.0
  for group in groups:
    requireAtLeast(group, 2, "bartlettTest")
    if hasNaN(group):
      return HypothesisTestResult()
    let groupDegreesOfFreedom = float(group.size - 1)
    let groupVariance = variance(group, ddof = 1)
    if groupVariance == 0.0:
      raise newException(
        ValueError, "bartlettTest is undefined when a group has zero variance"
      )
    totalSize += float(group.size)
    pooledSumOfSquares += groupDegreesOfFreedom * groupVariance
    sumOfLogVariances += groupDegreesOfFreedom * ln(groupVariance)
    sumOfReciprocalDegrees += 1.0 / groupDegreesOfFreedom
  let groupCount = float(groups.len)
  let withinDegreesOfFreedom = totalSize - groupCount
  let pooledVariance = pooledSumOfSquares / withinDegreesOfFreedom
  let numerator = withinDegreesOfFreedom * ln(pooledVariance) - sumOfLogVariances
  let correction =
    1.0 +
    (sumOfReciprocalDegrees - 1.0 / withinDegreesOfFreedom) / (3.0 * (groupCount - 1.0))
  result.statistic = numerator / correction
  result.degreesOfFreedom = groupCount - 1.0
  result.pValue = chiSquaredSurvival(result.statistic, result.degreesOfFreedom)

# ---------------------------------------------------------------------------
# Kolmogorov-Smirnov tests
# ---------------------------------------------------------------------------

proc kolmogorovSmirnovTest*[T: SomeNumber](
    sample: NDArray[T], cdf: proc(value: float): float, alternative = twoSided
): HypothesisTestResult =
  ## Tests whether `sample` comes from the distribution with cumulative
  ## distribution function `cdf`, for example
  ## `proc(value: float): float = normalCdf(value, 10.0, 2.0)`.
  ##
  ## The statistic is the largest distance between the sample's empirical
  ## cdf and `cdf`: in either direction for `twoSided`, the empirical cdf
  ## above `cdf` for `greater`, and below it for `less`. The p-value is
  ## exact except for very large samples. Matches `scipy.stats.kstest` (and
  ## `ks_1samp`).
  result = HypothesisTestResult()
  requireAtLeast(sample, 1, "kolmogorovSmirnovTest")
  if hasNaN(sample):
    return HypothesisTestResult()
  let sortedValues = sortedArray(sample.ravel()).toSeq()
  let sampleSize = sortedValues.len
  var largestDistanceAbove = 0.0
  var largestDistanceBelow = 0.0
  for index, value in sortedValues:
    let cdfValue = cdf(float(value))
    largestDistanceAbove =
      max(largestDistanceAbove, float(index + 1) / float(sampleSize) - cdfValue)
    largestDistanceBelow =
      max(largestDistanceBelow, cdfValue - float(index) / float(sampleSize))
  case alternative
  of twoSided:
    result.statistic = max(largestDistanceAbove, largestDistanceBelow)
    result.pValue = kolmogorovSmirnovSurvival(result.statistic, sampleSize)
  of greater:
    result.statistic = largestDistanceAbove
    result.pValue = smirnovSurvival(result.statistic, sampleSize)
  of less:
    result.statistic = largestDistanceBelow
    result.pValue = smirnovSurvival(result.statistic, sampleSize)

proc twoSampleBoundaryProbability(
    firstSize, secondSize, threshold: int, alternative: Alternative
): float =
  ## The exact probability that a random interleaving of the two sorted
  ## samples reaches a cdf gap of at least threshold / (n1 n2) somewhere.
  ##
  ## The interleaving is a path through the grid from (0, 0) to (n1, n2):
  ## a step in i takes the next value of the first sample, a step in j the
  ## next value of the second. At (i, j) the cdf gap is
  ## (i n2 - j n1) / (n1 n2). Every path is equally likely, so from (i, j)
  ## the path steps in i with probability (n1 - i) / (n1 + n2 - i - j).
  ##
  ## For each point this tracks the probability of reaching it, and of
  ## reaching it having already touched the boundary. Both are sums of
  ## positive terms, so tiny p-values keep their precision.
  proc isOnOrBeyondBoundary(firstIndex, secondIndex: int): bool =
    let gap = firstIndex * secondSize - secondIndex * firstSize
    case alternative
    of twoSided:
      result = abs(gap) >= threshold
    of greater:
      result = gap >= threshold
    of less:
      result = -gap >= threshold

  let totalSize = firstSize + secondSize
  var reachProbability = newSeq[float](secondSize + 1)
  var touchedProbability = newSeq[float](secondSize + 1)
  for firstIndex in 0 .. firstSize:
    for secondIndex in 0 .. secondSize:
      var reach = 0.0
      var touched = 0.0
      if firstIndex == 0 and secondIndex == 0:
        reach = 1.0
      if firstIndex > 0:
        # Arrived by a step in i from (firstIndex - 1, secondIndex), which
        # is still held in this column of the arrays.
        let remaining = totalSize - (firstIndex - 1) - secondIndex
        let stepProbability = float(firstSize - firstIndex + 1) / float(remaining)
        reach += reachProbability[secondIndex] * stepProbability
        touched += touchedProbability[secondIndex] * stepProbability
      if secondIndex > 0:
        # Arrived by a step in j from (firstIndex, secondIndex - 1), already
        # updated for this row.
        let remaining = totalSize - firstIndex - (secondIndex - 1)
        let stepProbability = float(secondSize - secondIndex + 1) / float(remaining)
        reach += reachProbability[secondIndex - 1] * stepProbability
        touched += touchedProbability[secondIndex - 1] * stepProbability
      if isOnOrBeyondBoundary(firstIndex, secondIndex):
        touched = reach
      reachProbability[secondIndex] = reach
      touchedProbability[secondIndex] = touched
  result = touchedProbability[secondSize]

proc twoSampleKolmogorovSmirnov*[T: SomeNumber](
    first, second: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether two samples come from the same distribution. The
  ## statistic is the largest distance between their empirical cdfs: in
  ## either direction for `twoSided`, the first sample's cdf above the
  ## second's for `greater`, and below it for `less`.
  ##
  ## The p-value is exact when neither sample has more than 10,000 values,
  ## and otherwise asymptotic. Matches `scipy.stats.ks_2samp`.
  result = HypothesisTestResult()
  requireAtLeast(first, 1, "twoSampleKolmogorovSmirnov")
  requireAtLeast(second, 1, "twoSampleKolmogorovSmirnov")
  if hasNaN(first) or hasNaN(second):
    return HypothesisTestResult()
  let firstValues = sortedArray(first.ravel()).toSeq()
  let secondValues = sortedArray(second.ravel()).toSeq()
  let firstSize = firstValues.len
  let secondSize = secondValues.len

  # Walk through the distinct values in order. After each one the cdf gap,
  # scaled by n1 n2 to keep it a whole number, is i n2 - j n1, where i and j
  # count the values so far from each sample.
  var firstIndex = 0
  var secondIndex = 0
  var largestGapAbove = 0
  var largestGapBelow = 0
  while firstIndex < firstSize or secondIndex < secondSize:
    var currentValue: float
    if secondIndex >= secondSize or (
      firstIndex < firstSize and firstValues[firstIndex] <= secondValues[secondIndex]
    ):
      currentValue = float(firstValues[firstIndex])
    else:
      currentValue = float(secondValues[secondIndex])
    while firstIndex < firstSize and float(firstValues[firstIndex]) == currentValue:
      firstIndex += 1
    while secondIndex < secondSize and float(secondValues[secondIndex]) == currentValue:
      secondIndex += 1
    let gap = firstIndex * secondSize - secondIndex * firstSize
    largestGapAbove = max(largestGapAbove, gap)
    largestGapBelow = max(largestGapBelow, -gap)

  var scaledStatistic: int
  case alternative
  of twoSided:
    scaledStatistic = max(largestGapAbove, largestGapBelow)
  of greater:
    scaledStatistic = largestGapAbove
  of less:
    scaledStatistic = largestGapBelow
  result.statistic = float(scaledStatistic) / float(firstSize * secondSize)
  if scaledStatistic == 0:
    result.pValue = 1.0
  elif max(firstSize, secondSize) <= 10_000:
    result.pValue =
      twoSampleBoundaryProbability(firstSize, secondSize, scaledStatistic, alternative)
  else:
    let largerSize = float(max(firstSize, secondSize))
    let smallerSize = float(min(firstSize, secondSize))
    let effectiveSize = largerSize * smallerSize / (largerSize + smallerSize)
    if alternative == twoSided:
      result.pValue =
        kolmogorovSmirnovSurvival(result.statistic, int(round(effectiveSize)))
    else:
      let zScore = sqrt(effectiveSize) * result.statistic
      result.pValue = exp(
        -2.0 * zScore * zScore -
          2.0 * zScore * (largerSize + 2.0 * smallerSize) /
          sqrt(largerSize * smallerSize * (largerSize + smallerSize)) / 3.0
      )
  result.pValue = clamp(result.pValue, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Shapiro-Wilk test
# ---------------------------------------------------------------------------

proc evaluateAscendingPolynomial(
    coefficients: openArray[float], variable: float
): float =
  ## Evaluates c[0] + c[1] * x + c[2] * x^2 + ...
  for index in countdown(coefficients.high, 0):
    result = result * variable + coefficients[index]

proc shapiroWilkCoefficients(sampleSize: int): seq[float] =
  ## The weights for the first half of the sorted sample, from Royston's
  ## approximation (algorithm AS R94).
  let halfSize = sampleSize div 2
  result = newSeq[float](halfSize)
  if sampleSize == 3:
    result[0] = sqrt(0.5)
    return
  const
    firstWeightPolynomial = [0.0, 0.221157, -0.147981, -2.071190, 4.434685, -2.706056]
    secondWeightPolynomial = [0.0, 0.042981, -0.293762, -1.752461, 5.682633, -3.582633]
  # Approximate expected values of the smallest normal order statistics.
  var expectedOrderStatistics = newSeq[float](halfSize)
  var sumOfSquares = 0.0
  for index in 1 .. halfSize:
    let orderStatistic =
      normalQuantile((float(index) - 0.375) / (float(sampleSize) + 0.25))
    expectedOrderStatistics[index - 1] = orderStatistic
    sumOfSquares += orderStatistic * orderStatistic
  sumOfSquares *= 2.0
  let rootSumOfSquares = sqrt(sumOfSquares)
  let reciprocalRootSize = 1.0 / sqrt(float(sampleSize))
  let firstWeight =
    evaluateAscendingPolynomial(firstWeightPolynomial, reciprocalRootSize) -
    expectedOrderStatistics[0] / rootSumOfSquares
  var firstIndexFromScale: int
  var scale: float
  if sampleSize > 5:
    firstIndexFromScale = 3
    let secondWeight =
      -expectedOrderStatistics[1] / rootSumOfSquares +
      evaluateAscendingPolynomial(secondWeightPolynomial, reciprocalRootSize)
    scale = sqrt(
      (
        sumOfSquares - 2.0 * expectedOrderStatistics[0] * expectedOrderStatistics[0] -
        2.0 * expectedOrderStatistics[1] * expectedOrderStatistics[1]
      ) / (1.0 - 2.0 * firstWeight * firstWeight - 2.0 * secondWeight * secondWeight)
    )
    result[1] = secondWeight
  else:
    firstIndexFromScale = 2
    scale = sqrt(
      (sumOfSquares - 2.0 * expectedOrderStatistics[0] * expectedOrderStatistics[0]) /
        (1.0 - 2.0 * firstWeight * firstWeight)
    )
  result[0] = firstWeight
  for index in firstIndexFromScale .. halfSize:
    result[index - 1] = -expectedOrderStatistics[index - 1] / scale

proc shapiroWilk*[T: SomeNumber](sample: NDArray[T]): HypothesisTestResult =
  ## Tests whether `sample` comes from a normal distribution. The statistic
  ## is W, which is close to 1 for normal data; a small p-value suggests the
  ## data are not normal. Uses Royston's approximation (algorithm AS R94),
  ## for 3 to 5000 values. Matches `scipy.stats.shapiro`.
  result = HypothesisTestResult()
  requireAtLeast(sample, 3, "shapiroWilk")
  if sample.size > 5000:
    raise newException(ValueError, "shapiroWilk supports at most 5000 values")
  if hasNaN(sample):
    return
  let sortedValues = sortedArray(sample.ravel().astype(float)).toSeq()
  let sampleSize = sortedValues.len
  let valueRange = sortedValues[^1] - sortedValues[0]
  if valueRange == 0.0:
    raise newException(ValueError, "shapiroWilk is undefined when all values are equal")
  let weights = shapiroWilkCoefficients(sampleSize)

  # W is the squared weighted spread of the order statistics divided by the
  # sum of squared deviations. Values are scaled by the range for accuracy.
  var weightedSpread = 0.0
  for index in 0 ..< weights.len:
    weightedSpread +=
      weights[index] * (sortedValues[sampleSize - 1 - index] - sortedValues[index]) /
      valueRange
  let scaledMean = mean(toNDArray(sortedValues)) / valueRange
  var sumOfSquaredDeviations = 0.0
  for value in sortedValues:
    let deviation = value / valueRange - scaledMean
    sumOfSquaredDeviations += deviation * deviation
  let statistic = min(weightedSpread * weightedSpread / sumOfSquaredDeviations, 1.0)
  result.statistic = statistic

  let size = float(sampleSize)
  if sampleSize == 3:
    # The exact distribution of W for three values.
    const
      sixOverPi = 6.0 / PI
      arcsinOfRootThreeQuarters = PI / 3.0
    result.pValue =
      max(sixOverPi * (arcsin(sqrt(statistic)) - arcsinOfRootThreeQuarters), 0.0)
    return
  var transformedStatistic = ln(1.0 - statistic)
  var transformedMean, transformedStandardDeviation: float
  if sampleSize <= 11:
    let upperLimit = evaluateAscendingPolynomial([-2.273, 0.459], size)
    if transformedStatistic >= upperLimit:
      result.pValue = 1e-99
      return
    transformedStatistic = -ln(upperLimit - transformedStatistic)
    transformedMean =
      evaluateAscendingPolynomial([0.5440, -0.39978, 0.025054, -6.714e-4], size)
    transformedStandardDeviation =
      exp(evaluateAscendingPolynomial([1.3822, -0.77857, 0.062767, -0.0020322], size))
  else:
    let logSize = ln(size)
    transformedMean =
      evaluateAscendingPolynomial([-1.5861, -0.31082, -0.083751, 0.0038915], logSize)
    transformedStandardDeviation =
      exp(evaluateAscendingPolynomial([-0.4803, -0.082676, 0.0030302], logSize))
  result.pValue = normalSurvival(
    (transformedStatistic - transformedMean) / transformedStandardDeviation
  )

# ---------------------------------------------------------------------------
# Correlation tests
# ---------------------------------------------------------------------------

proc correlationTestResult(
    coefficient: float, sampleSize: int, alternative: Alternative
): HypothesisTestResult =
  ## Tests a correlation coefficient against zero using the t distribution
  ## with n - 2 degrees of freedom.
  result = HypothesisTestResult()
  result.statistic = coefficient
  result.degreesOfFreedom = float(sampleSize - 2)
  let tStatistic =
    coefficient * sqrt(result.degreesOfFreedom / (1.0 - coefficient * coefficient))
  result.pValue = pValueFromT(tStatistic, result.degreesOfFreedom, alternative)

proc pearsonTest*[T: SomeNumber](
    x, y: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether the Pearson correlation between `x` and `y` is zero. The
  ## statistic is the correlation coefficient. Matches
  ## `scipy.stats.pearsonr`.
  result = HypothesisTestResult()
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
  result = HypothesisTestResult()
  requirePairedValues(x, y, 3, "spearmanTest")
  if hasNaN(x) or hasNaN(y):
    return HypothesisTestResult()
  result = correlationTestResult(spearmanCorrelation(x, y), x.size, alternative)

proc kendallExactPValue(
    sampleSize, concordantPairs: int, alternative: Alternative
): float =
  ## The exact p-value of Kendall's tau without ties, from the distribution
  ## of the number of concordant pairs over all n! orderings. A port of
  ## scipy's `_kendall_p_exact`.
  let totalPairs = sampleSize * (sampleSize - 1) div 2
  let inRightTail = concordantPairs >= totalPairs - concordantPairs
  let smallerCount = min(concordantPairs, totalPairs - concordantPairs)
  var twoSidedProbability: float
  var probabilityAtCount: float
  if sampleSize == 1:
    twoSidedProbability = 1.0
    probabilityAtCount = 1.0
  elif sampleSize == 2:
    twoSidedProbability = 1.0
    probabilityAtCount = 0.5
  elif smallerCount == 0:
    let factorial = exp(lgamma(float(sampleSize + 1)))
    twoSidedProbability = 2.0 / factorial
    probabilityAtCount = twoSidedProbability / 2.0
  elif smallerCount == 1:
    let factorial = exp(lgamma(float(sampleSize + 1)))
    twoSidedProbability = 2.0 / (factorial / float(sampleSize))
    probabilityAtCount = float(sampleSize - 1) / factorial
  elif 4 * smallerCount == sampleSize * (sampleSize - 1) and alternative == twoSided:
    return 1.0
  else:
    # counts[c] is the probability of exactly c concordant pairs among the
    # first j values, built up one value at a time. Dividing by j at each
    # step keeps the numbers in range.
    var counts = newSeq[float](smallerCount + 1)
    counts[0] = 1.0
    counts[1] = 1.0
    for size in 3 .. sampleSize:
      for index in 1 .. smallerCount:
        counts[index] += counts[index - 1]
      if size <= smallerCount:
        for index in countdown(smallerCount, size):
          counts[index] -= counts[index - size]
      for index in 0 .. smallerCount:
        counts[index] /= float(size)
    twoSidedProbability = sum(counts)
    probabilityAtCount = counts[smallerCount] / 2.0
  result = twoSidedProbability
  if alternative != twoSided:
    if inRightTail == (alternative == greater):
      result = twoSidedProbability / 2.0
    else:
      result = 1.0 - twoSidedProbability / 2.0 + probabilityAtCount
  result = clamp(result, 0.0, 1.0)

proc kendallTauTest*[T: SomeNumber](
    x, y: NDArray[T], alternative = twoSided
): HypothesisTestResult =
  ## Tests whether Kendall's tau-b between `x` and `y` is zero. The
  ## statistic is tau-b. Matches `scipy.stats.kendalltau`, including how it
  ## chooses the p-value method: exact when there are no ties and at most 33
  ## values (or nearly every pair agrees), and otherwise the normal
  ## approximation with tie corrections.
  result = HypothesisTestResult()
  requirePairedValues(x, y, 2, "kendallTauTest")
  if hasNaN(x) or hasNaN(y):
    return HypothesisTestResult()
  result.statistic = kendallTau(x, y)
  if result.statistic.isNaN:
    # x or y is constant, so there is no correlation to test.
    return
  let counts = countKendallPairs(x, y)
  let hasTies = counts.pairsTiedInX > 0 or counts.pairsTiedInY > 0
  let fewDiscordantPairs =
    min(counts.discordantPairs, counts.totalPairs - counts.discordantPairs) <= 1
  if not hasTies and (counts.sampleSize <= 33 or fewDiscordantPairs):
    result.pValue = kendallExactPValue(
      counts.sampleSize, counts.totalPairs - counts.discordantPairs, alternative
    )
    return
  let size = float(counts.sampleSize)
  let orderedPairs = size * (size - 1.0)
  let variance =
    (
      orderedPairs * (2.0 * size + 5.0) - counts.xTieVarianceTerm -
      counts.yTieVarianceTerm
    ) / 18.0 +
    2.0 * float(counts.pairsTiedInX) * float(counts.pairsTiedInY) / orderedPairs +
    counts.xTieCubicTerm * counts.yTieCubicTerm / (9.0 * orderedPairs * (size - 2.0))
  let zScore = float(concordantMinusDiscordant(counts)) / sqrt(variance)
  case alternative
  of twoSided:
    result.pValue = 2.0 * normalSurvival(abs(zScore))
  of less:
    result.pValue = normalCdf(zScore)
  of greater:
    result.pValue = normalSurvival(zScore)
  result.pValue = clamp(result.pValue, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Multiple comparisons
# ---------------------------------------------------------------------------

type PValueAdjustment* = enum
  bonferroni ## controls the family-wise error rate; the most conservative
  holm ## controls the family-wise error rate; never less powerful than bonferroni
  benjaminiHochberg ## controls the false discovery rate

proc adjustPValues*(
    pValues: NDArray[float], adjustment: PValueAdjustment
): NDArray[float] =
  ## Adjusts p-values for testing several hypotheses at once, returning them
  ## in the input order. Compare the adjusted p-values with the significance
  ## level as usual. Matches `statsmodels.stats.multitest.multipletests`
  ## with methods "bonferroni", "holm" and "fdr_bh".
  ##
  ## A NaN p-value makes every adjusted p-value NaN, as they all depend on
  ## each other.
  if hasNaN(pValues):
    return full(pValues.shape, NaN)
  if pValues.size > 0 and (min(pValues) < 0.0 or max(pValues) > 1.0):
    raise newException(ValueError, "p-values must be between 0 and 1")
  let testCount = float(pValues.size)
  let sortedPValues = sortedArray(pValues).toSeq()
  let sortOrder = argsort(pValues).toSeq()
  var adjustedFlat = newSeq[float](pValues.size)
  case adjustment
  of bonferroni:
    for position, pValue in sortedPValues:
      adjustedFlat[sortOrder[position]] = min(pValue * testCount, 1.0)
  of holm:
    # Each p-value is multiplied by the number of hypotheses not yet
    # rejected, and adjusted p-values may never decrease.
    var runningMaximum = 0.0
    for position, pValue in sortedPValues:
      let scaledPValue = min(pValue * (testCount - float(position)), 1.0)
      runningMaximum = max(runningMaximum, scaledPValue)
      adjustedFlat[sortOrder[position]] = runningMaximum
  of benjaminiHochberg:
    # Working down from the largest p-value, each is scaled by
    # count / rank, and adjusted p-values may never increase.
    var runningMinimum = 1.0
    for position in countdown(sortedPValues.high, 0):
      let scaledPValue = sortedPValues[position] * testCount / float(position + 1)
      runningMinimum = min(runningMinimum, scaledPValue)
      adjustedFlat[sortOrder[position]] = runningMinimum
  result = toNDArray(adjustedFlat).reshape(pValues.shape)
