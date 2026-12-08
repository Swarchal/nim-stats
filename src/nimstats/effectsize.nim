## Effect sizes: how large a difference or association is, as opposed to
## whether it is statistically significant.
##
## - `cohensD` and `hedgesG`: a difference in means in units of standard
##   deviation
## - `etaSquared`: the share of the total variance explained by group
##   membership
## - `rankBiserialCorrelation`: the rank-based effect size that goes with the
##   Mann-Whitney U test
##
## ```nim
## echo cohensD(treated, control), " ", hedgesG(treated, control)
## ```
##
## A NaN in the input makes the result NaN. Invalid input, such as too few
## values or constant samples where the effect size is undefined, raises a
## `ValueError`.

import std/math
import num
import ./[descriptive, validation]

proc pooledStandardDeviation[T: SomeNumber](first, second: NDArray[T]): float =
  ## sqrt(((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)), with sample
  ## (ddof = 1) variances.
  let firstSize = float(first.size)
  let secondSize = float(second.size)
  let pooledVariance =
    (
      (firstSize - 1.0) * variance(first, ddof = 1) +
      (secondSize - 1.0) * variance(second, ddof = 1)
    ) / (firstSize + secondSize - 2.0)
  result = sqrt(pooledVariance)

proc cohensD*[T: SomeNumber](first, second: NDArray[T]): float =
  ## Cohen's d for two independent samples: `(mean(first) - mean(second))`
  ## divided by the pooled sample standard deviation. Matches
  ## `pingouin.compute_effsize(first, second, eftype="cohen")`.
  requireAtLeast(first, 2, "cohensD")
  requireAtLeast(second, 2, "cohensD")
  if hasNaN(first) or hasNaN(second):
    return NaN
  let standardDeviation = pooledStandardDeviation(first, second)
  if standardDeviation == 0.0:
    raise
      newException(ValueError, "cohensD is undefined when both samples are constant")
  result = (mean(first) - mean(second)) / standardDeviation

proc cohensD*[T: SomeNumber](sample: NDArray[T], populationMean: float): float =
  ## Cohen's d for one sample: `(mean(sample) - populationMean)` divided by
  ## the sample standard deviation. Matches
  ## `pingouin.compute_effsize(sample, populationMean, eftype="cohen")`.
  requireAtLeast(sample, 2, "cohensD")
  if hasNaN(sample):
    return NaN
  let standardDeviation = std(sample, ddof = 1)
  if standardDeviation == 0.0:
    raise newException(ValueError, "cohensD is undefined when all values are equal")
  result = (mean(sample) - populationMean) / standardDeviation

proc hedgesG*[T: SomeNumber](first, second: NDArray[T]): float =
  ## Hedges' g: Cohen's d multiplied by a correction for its upward bias in
  ## small samples. This uses the exact correction (Hedges 1981)
  ##
  ##   J = Γ(df / 2) / (sqrt(df / 2) * Γ((df - 1) / 2)),  df = n1 + n2 - 2
  ##
  ## computed through `lgamma`. pingouin's `compute_effsize(eftype="hedges")`
  ## uses the approximation J ≈ 1 - 3 / (4 * df - 1), which differs from the
  ## exact value by under 0.1% once df is 10 or more.
  let effectSize = cohensD(first, second)
  if effectSize.isNaN:
    return NaN
  let degreesOfFreedom = float(first.size + second.size - 2)
  let correction = exp(
    lgamma(degreesOfFreedom / 2.0) - ln(sqrt(degreesOfFreedom / 2.0)) -
      lgamma((degreesOfFreedom - 1.0) / 2.0)
  )
  result = effectSize * correction

proc etaSquared*[T: SomeNumber](groups: openArray[NDArray[T]]): float =
  ## Eta squared for a one-way design: the between-groups sum of squares
  ## divided by the total sum of squares. Matches the `n2` column of
  ## `pingouin.anova(..., effsize="n2")` for one between-subjects factor.
  if groups.len < 2:
    raise newException(ValueError, "etaSquared requires at least two groups")
  var totalSize = 0
  var grandTotal = 0.0
  for group in groups:
    requireAtLeast(group, 1, "etaSquared")
    if hasNaN(group):
      return NaN
    totalSize += group.size
    grandTotal += float(sum(group))
  let grandMean = grandTotal / float(totalSize)

  var betweenGroupsSumOfSquares = 0.0
  var totalSumOfSquares = 0.0
  for group in groups:
    betweenGroupsSumOfSquares += float(group.size) * pow(mean(group) - grandMean, 2.0)
    for value in group:
      totalSumOfSquares += pow(float(value) - grandMean, 2.0)
  if totalSumOfSquares == 0.0:
    raise newException(ValueError, "etaSquared is undefined when all values are equal")
  result = betweenGroupsSumOfSquares / totalSumOfSquares

proc rankBiserialCorrelation*[T: SomeNumber](first, second: NDArray[T]): float =
  ## The rank-biserial correlation, 2 * U / (n1 * n2) - 1, where U is the
  ## Mann-Whitney U statistic for `first` as returned by `mannWhitneyU`.
  ## It runs from -1 (every value in `first` is below every value in
  ## `second`) to 1 (every value in `first` is above). Matches the `RBC`
  ## column of `pingouin.mwu(first, second)`.
  requireAtLeast(first, 1, "rankBiserialCorrelation")
  requireAtLeast(second, 1, "rankBiserialCorrelation")
  if hasNaN(first) or hasNaN(second):
    return NaN
  # U for `first` from the sum of its ranks among both samples, as in
  # `mannWhitneyU`. Computed here so that all-equal values give 0 rather
  # than the error `mannWhitneyU` raises for its p-value.
  let firstSize = float(first.size)
  let combined = concat([first.ravel(), second.ravel()])
  let firstRankSum = sum(rankData(combined)[0 ..< first.size])
  let firstU = firstRankSum - firstSize * (firstSize + 1.0) / 2.0
  result = 2.0 * firstU / float(first.size * second.size) - 1.0
