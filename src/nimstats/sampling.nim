## Random sampling, bootstrap confidence intervals and permutation tests.
##
## Everything here draws from `num`'s random number generator (the global
## generator of `std/random`), so `num.seed` makes the results reproducible:
##
## ```nim
## import num, nimstats/sampling
##
## seed(42)
## let draws = gammaSample(1000, shape = 2.0, scale = 3.0)
## ```
##
## Results are random: two runs give different answers unless the generator
## is seeded with the same value first.
##
## Invalid input, such as a negative count or a negative standard deviation,
## raises a `ValueError`. A NaN in the data given to a bootstrap or
## permutation test gives a NaN result.

import std/[fenv, math, random]
import num
import ./[alternative, distributions, validation]

export Alternative

type
  BootstrapMethod* = enum
    ## How `bootstrapConfidenceInterval` turns the bootstrap distribution
    ## into an interval. The names follow `scipy.stats.bootstrap`.
    percentileInterval ## the quantiles of the bootstrap distribution
    basicInterval ## the percentile interval reflected about the observed statistic
    biasCorrectedAcceleratedInterval ## BCa: percentiles adjusted for bias and skew

  BootstrapResult* = object
    lower*: float = NaN
    upper*: float = NaN
    standardError*: float = NaN
      ## standard deviation (ddof = 1) of the bootstrap distribution

  PermutationTestResult* = object
    statistic*: float = NaN ## the statistic of the data as given
    pValue*: float = NaN
    nullDistribution*: NDArray[float]
      ## the statistic of every permutation that was tried

# ---------------------------------------------------------------------------
# Input checks
# ---------------------------------------------------------------------------

proc requireValidCount(count: int, procName: string) =
  if count < 0:
    raise newException(
      ValueError, procName & " requires a count that is not negative, got " & $count
    )

proc requirePositiveParameter(parameter: float, name, procName: string) =
  if parameter.isNaN or parameter <= 0.0:
    raise newException(
      ValueError, procName & ": " & name & " must be positive, got " & $parameter
    )

proc requireProbabilityParameter(probability: float, procName: string) =
  if probability.isNaN or probability < 0.0 or probability > 1.0:
    raise newException(
      ValueError,
      procName & ": probability must be between 0 and 1, got " & $probability,
    )

# ---------------------------------------------------------------------------
# Single draws, shared by the samplers below
# ---------------------------------------------------------------------------

proc drawOpenUniform(): float =
  ## A uniform draw on the open interval (0, 1), safe to take the log of.
  result = rand(1.0)
  while result <= 0.0 or result >= 1.0:
    result = rand(1.0)

proc drawStandardNormal(): float =
  ## A standard normal draw by the Box-Muller transform.
  let radius = sqrt(-2.0 * ln(drawOpenUniform()))
  result = radius * cos(2.0 * PI * rand(1.0))

proc drawGamma(shape: float): float =
  ## A gamma draw with scale 1, by the method of Marsaglia and Tsang (2000).
  ##
  ## The method needs shape >= 1. A smaller shape uses the identity
  ## Gamma(shape) = Gamma(shape + 1) * U^(1 / shape).
  if shape < 1.0:
    return drawGamma(shape + 1.0) * pow(drawOpenUniform(), 1.0 / shape)
  let offset = shape - 1.0 / 3.0
  let spread = 1.0 / sqrt(9.0 * offset)
  while true:
    let normalDraw = drawStandardNormal()
    let cubeRoot = 1.0 + spread * normalDraw
    if cubeRoot <= 0.0:
      continue
    let candidate = cubeRoot * cubeRoot * cubeRoot
    let uniformDraw = drawOpenUniform()
    let acceptanceBound =
      0.5 * normalDraw * normalDraw + offset - offset * candidate +
      offset * ln(candidate)
    if ln(uniformDraw) < acceptanceBound:
      return offset * candidate

proc drawChiSquared(degreesOfFreedom: float): float =
  result = 2.0 * drawGamma(degreesOfFreedom / 2.0)

proc drawFromCumulativeTable(
    cumulativeProbabilities: seq[float], count: int
): NDArray[int] =
  ## `count` draws by inversion for a discrete distribution on 0, 1, 2, ...:
  ## for each uniform draw, the smallest index whose cumulative probability
  ## is at least that draw.
  var uniformDraws = newSeq[float](count)
  for index in 0 ..< count:
    uniformDraws[index] = rand(1.0)
  result = searchsorted(toNDArray(cumulativeProbabilities), toNDArray(uniformDraws))

# ---------------------------------------------------------------------------
# Random samples
# ---------------------------------------------------------------------------

proc normalSample*(count: int, mean = 0.0, standardDeviation = 1.0): NDArray[float] =
  ## `count` draws from a normal distribution, from `num`'s `normal`. Like
  ## `scipy.stats.norm.rvs`. The results are random.
  requireValidCount(count, "normalSample")
  requirePositiveParameter(standardDeviation, "standardDeviation", "normalSample")
  result = normal(mean, standardDeviation, count)

proc studentTSample*(count: int, degreesOfFreedom: float): NDArray[float] =
  ## `count` draws from Student's t distribution, each a standard normal draw
  ## divided by sqrt(chi-squared / degreesOfFreedom). Like
  ## `scipy.stats.t.rvs`. The results are random.
  requireValidCount(count, "studentTSample")
  requirePositiveParameter(degreesOfFreedom, "degreesOfFreedom", "studentTSample")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    let chiSquaredDraw = drawChiSquared(degreesOfFreedom)
    draws[index] = drawStandardNormal() / sqrt(chiSquaredDraw / degreesOfFreedom)
  result = toNDArray(draws)

proc chiSquaredSample*(count: int, degreesOfFreedom: float): NDArray[float] =
  ## `count` draws from a chi-squared distribution, which is a gamma
  ## distribution with shape degreesOfFreedom / 2 and scale 2. Like
  ## `scipy.stats.chi2.rvs`. The results are random.
  requireValidCount(count, "chiSquaredSample")
  requirePositiveParameter(degreesOfFreedom, "degreesOfFreedom", "chiSquaredSample")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    draws[index] = drawChiSquared(degreesOfFreedom)
  result = toNDArray(draws)

proc fSample*(
    count: int, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): NDArray[float] =
  ## `count` draws from an F distribution, each the ratio of two independent
  ## chi-squared draws divided by their degrees of freedom. Like
  ## `scipy.stats.f.rvs`. The results are random.
  requireValidCount(count, "fSample")
  requirePositiveParameter(
    numeratorDegreesOfFreedom, "numeratorDegreesOfFreedom", "fSample"
  )
  requirePositiveParameter(
    denominatorDegreesOfFreedom, "denominatorDegreesOfFreedom", "fSample"
  )
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    let numerator =
      drawChiSquared(numeratorDegreesOfFreedom) / numeratorDegreesOfFreedom
    let denominator =
      drawChiSquared(denominatorDegreesOfFreedom) / denominatorDegreesOfFreedom
    draws[index] = numerator / denominator
  result = toNDArray(draws)

proc multivariateNormalSample*(
    count: int, mean, covariance: NDArray[float]
): NDArray[float] =
  ## `count` draws from a multivariate normal distribution, one per row of
  ## the count x d result: `mean + L z`, where `L` is the Cholesky factor of
  ## `covariance` and `z` holds independent standard normal draws. Like
  ## `scipy.stats.multivariate_normal.rvs`. The results are random.
  ##
  ## Raises a `ValueError` if `covariance` is not a symmetric
  ## positive-definite d x d matrix, for a `mean` of length d.
  requireValidCount(count, "multivariateNormalSample")
  let lowerFactor =
    covarianceCholeskyFactor(mean, covariance, "multivariateNormalSample")
  let dimension = mean.size
  var standardDraws = newSeq[float](count * dimension)
  for index in 0 ..< standardDraws.len:
    standardDraws[index] = drawStandardNormal()
  let standardRows = toNDArray(standardDraws).reshape(count, dimension)
  result = matmul(standardRows, lowerFactor.transpose()) + mean.reshape(1, dimension)

proc gammaSample*(count: int, shape: float, scale = 1.0): NDArray[float] =
  ## `count` draws from a gamma distribution, by the method of Marsaglia and
  ## Tsang. Like `scipy.stats.gamma.rvs`. The results are random.
  requireValidCount(count, "gammaSample")
  requirePositiveParameter(shape, "shape", "gammaSample")
  requirePositiveParameter(scale, "scale", "gammaSample")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    draws[index] = scale * drawGamma(shape)
  result = toNDArray(draws)

proc betaSample*(count: int, shapeA, shapeB: float): NDArray[float] =
  ## `count` draws from a beta distribution, each X / (X + Y) for independent
  ## gamma draws X and Y with shapes `shapeA` and `shapeB`. Like
  ## `scipy.stats.beta.rvs`. The results are random.
  requireValidCount(count, "betaSample")
  requirePositiveParameter(shapeA, "shapeA", "betaSample")
  requirePositiveParameter(shapeB, "shapeB", "betaSample")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    let firstGamma = drawGamma(shapeA)
    let secondGamma = drawGamma(shapeB)
    draws[index] = firstGamma / (firstGamma + secondGamma)
  result = toNDArray(draws)

proc uniformSample*(count: int, lower = 0.0, upper = 1.0): NDArray[float] =
  ## `count` draws from the uniform distribution on [lower, upper). Like
  ## `scipy.stats.uniform.rvs`, which takes `loc = lower` and
  ## `scale = upper - lower`. The results are random.
  requireValidCount(count, "uniformSample")
  if lower.isNaN or upper.isNaN or upper <= lower:
    raise newException(ValueError, "uniformSample requires lower < upper")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    draws[index] = lower + rand(upper - lower)
  result = toNDArray(draws)

proc exponentialSample*(count: int, rate = 1.0): NDArray[float] =
  ## `count` draws from an exponential distribution, each -ln(U) / rate for a
  ## uniform draw U. Like `scipy.stats.expon.rvs` with `scale = 1 / rate`.
  ## The results are random.
  requireValidCount(count, "exponentialSample")
  requirePositiveParameter(rate, "rate", "exponentialSample")
  var draws = newSeq[float](count)
  for index in 0 ..< count:
    draws[index] = -ln(drawOpenUniform()) / rate
  result = toNDArray(draws)

proc binomialSample*(count, trials: int, probability: float): NDArray[int] =
  ## `count` draws from a binomial distribution, by inverting its cdf.
  ## Like `scipy.stats.binom.rvs`. The results are random.
  ##
  ## A table of the cdf at 0 .. trials is built first, so the memory used
  ## grows with `trials`.
  requireValidCount(count, "binomialSample")
  if trials < 0:
    raise newException(ValueError, "binomialSample: trials must not be negative")
  requireProbabilityParameter(probability, "binomialSample")
  var cumulativeProbabilities = newSeq[float](trials + 1)
  var runningTotal = 0.0
  for successes in 0 .. trials:
    runningTotal += binomialPmf(successes, trials, probability)
    cumulativeProbabilities[successes] = runningTotal
  # Rounding can leave the total just short of 1; the last value must catch
  # every uniform draw.
  cumulativeProbabilities[trials] = 1.0
  result = drawFromCumulativeTable(cumulativeProbabilities, count)

proc poissonSample*(count: int, rate: float): NDArray[int] =
  ## `count` draws from a Poisson distribution, by inverting its cdf.
  ## Like `scipy.stats.poisson.rvs`. The results are random.
  ##
  ## A table of the cdf is built first, up to rate + 40 sqrt(rate) + 40,
  ## beyond which the probability is negligible (far below 1e-16), so the
  ## memory used grows with `rate`.
  requireValidCount(count, "poissonSample")
  if rate.isNaN or rate < 0.0:
    raise
      newException(ValueError, "poissonSample: rate must not be negative, got " & $rate)
  let largestCount = int(ceil(rate + 40.0 * sqrt(rate) + 40.0))
  var cumulativeProbabilities = newSeq[float](largestCount + 1)
  var runningTotal = 0.0
  for eventCount in 0 .. largestCount:
    runningTotal += poissonPmf(eventCount, rate)
    cumulativeProbabilities[eventCount] = runningTotal
  cumulativeProbabilities[largestCount] = 1.0
  result = drawFromCumulativeTable(cumulativeProbabilities, count)

# ---------------------------------------------------------------------------
# Bootstrap confidence intervals
# ---------------------------------------------------------------------------

proc fractionAtOrBelow(values: seq[float], score: float): float =
  ## The fraction of `values` below `score`, counting values equal to it as
  ## half below: scipy's `percentileofscore(kind="mean")` divided by 100.
  var belowCount = 0
  var atOrBelowCount = 0
  for value in values:
    if value < score:
      belowCount += 1
    if value <= score:
      atOrBelowCount += 1
  result = float(belowCount + atOrBelowCount) / float(2 * values.len)

proc jackknifeAcceleration(
    sample: seq[float], statistic: proc(values: NDArray[float]): float
): float =
  ## The acceleration of the BCa interval, from the jackknife (leave one out)
  ## values of the statistic, as in `scipy.stats.bootstrap`.
  var leaveOneOutStatistics = newSeq[float](sample.len)
  for leftOutIndex in 0 ..< sample.len:
    var remaining = newSeqOfCap[float](sample.len - 1)
    for index in 0 ..< sample.len:
      if index != leftOutIndex:
        remaining.add(sample[index])
    leaveOneOutStatistics[leftOutIndex] = statistic(toNDArray(remaining))
  var jackknifeMean = 0.0
  for value in leaveOneOutStatistics:
    jackknifeMean += value
  jackknifeMean = jackknifeMean / float(sample.len)
  var sumOfCubes = 0.0
  var sumOfSquares = 0.0
  for value in leaveOneOutStatistics:
    let deviation = jackknifeMean - value
    sumOfCubes += deviation * deviation * deviation
    sumOfSquares += deviation * deviation
  result = sumOfCubes / (6.0 * pow(sumOfSquares, 1.5))

proc bootstrapConfidenceInterval*[T: SomeNumber](
    sample: NDArray[T],
    statistic: proc(values: NDArray[float]): float,
    confidenceLevel = 0.95,
    resampleCount = 9999,
    intervalMethod = percentileInterval,
): BootstrapResult =
  ## A two-sided bootstrap confidence interval for `statistic` of `sample`,
  ## from `resampleCount` resamples drawn with replacement. Like
  ## `scipy.stats.bootstrap` with one sample and `vectorized=False`; the
  ## interval definitions for each `BootstrapMethod` match scipy's. Note
  ## scipy's default method is BCa, here it is `percentileInterval`, and scipy's
  ## `method` argument is `intervalMethod` here since `method` is a Nim
  ## keyword.
  ##
  ## The results are random. A NaN in `sample`, or a NaN value of the
  ## statistic for any resample, gives a NaN result. A BCa interval is NaN
  ## when the data are degenerate (for example all values equal), where
  ## scipy also gives NaN.
  ##
  ## ```nim
  ## let meanOf = proc(values: NDArray[float]): float = mean(values)
  ## let interval = bootstrapConfidenceInterval(data, meanOf)
  ## ```
  requireAtLeast(sample, 2, "bootstrapConfidenceInterval")
  if confidenceLevel.isNaN or confidenceLevel <= 0.0 or confidenceLevel >= 1.0:
    raise newException(
      ValueError,
      "bootstrapConfidenceInterval: confidenceLevel must be between 0 and 1, got " &
        $confidenceLevel,
    )
  if resampleCount < 1:
    raise newException(
      ValueError, "bootstrapConfidenceInterval requires resampleCount of at least 1"
    )
  if hasNaN(sample):
    return BootstrapResult()

  let values = sample.astype(float).toSeq()
  let observedStatistic = statistic(toNDArray(values))
  var bootstrapStatistics = newSeq[float](resampleCount)
  var resample = newSeq[float](values.len)
  for resampleIndex in 0 ..< resampleCount:
    for position in 0 ..< values.len:
      resample[position] = values[rand(values.high)]
    bootstrapStatistics[resampleIndex] = statistic(toNDArray(resample))
  let bootstrapDistribution = toNDArray(bootstrapStatistics)
  if observedStatistic.isNaN or hasNaN(bootstrapDistribution):
    return BootstrapResult()

  result = BootstrapResult()
  if resampleCount >= 2:
    result.standardError = std(bootstrapDistribution, ddof = 1)
  let tailProbability = (1.0 - confidenceLevel) / 2.0
  case intervalMethod
  of percentileInterval:
    result.lower = quantile(bootstrapDistribution, tailProbability)
    result.upper = quantile(bootstrapDistribution, 1.0 - tailProbability)
  of basicInterval:
    result.lower =
      2.0 * observedStatistic - quantile(bootstrapDistribution, 1.0 - tailProbability)
    result.upper =
      2.0 * observedStatistic - quantile(bootstrapDistribution, tailProbability)
  of biasCorrectedAcceleratedInterval:
    let biasCorrection =
      normalQuantile(fractionAtOrBelow(bootstrapStatistics, observedStatistic))
    let acceleration = jackknifeAcceleration(values, statistic)
    let lowerNormalQuantile = normalQuantile(tailProbability)
    let upperNormalQuantile = -lowerNormalQuantile
    let lowerShifted = biasCorrection + lowerNormalQuantile
    let upperShifted = biasCorrection + upperNormalQuantile
    let adjustedLowerProbability =
      normalCdf(biasCorrection + lowerShifted / (1.0 - acceleration * lowerShifted))
    let adjustedUpperProbability =
      normalCdf(biasCorrection + upperShifted / (1.0 - acceleration * upperShifted))
    if adjustedLowerProbability.isNaN or adjustedUpperProbability.isNaN:
      return
    result.lower = quantile(bootstrapDistribution, adjustedLowerProbability)
    result.upper = quantile(bootstrapDistribution, adjustedUpperProbability)

# ---------------------------------------------------------------------------
# Permutation tests
# ---------------------------------------------------------------------------

proc permutationPValue(
    nullStatistics: seq[float],
    observedStatistic: float,
    alternative: Alternative,
    isExact: bool,
): float =
  ## The p-value as `scipy.stats.permutation_test` defines it. A randomised
  ## test adds 1 to the numerator and denominator, counting the observed
  ## data as one of the permutations, so the p-value is never 0. A small
  ## tolerance treats statistics that differ only by rounding as equal.
  let tolerance = abs(observedStatistic * 100.0 * epsilon(float64))
  let adjustment = (if isExact: 0 else: 1)
  var lessOrEqualCount = 0
  var greaterOrEqualCount = 0
  for nullStatistic in nullStatistics:
    if nullStatistic <= observedStatistic + tolerance:
      lessOrEqualCount += 1
    if nullStatistic >= observedStatistic - tolerance:
      greaterOrEqualCount += 1
  let denominator = float(nullStatistics.len + adjustment)
  let lessPValue = float(lessOrEqualCount + adjustment) / denominator
  let greaterPValue = float(greaterOrEqualCount + adjustment) / denominator
  case alternative
  of less:
    result = lessPValue
  of greater:
    result = greaterPValue
  of twoSided:
    result = min(2.0 * min(lessPValue, greaterPValue), 1.0)

proc advanceCombination(chosenIndices: var seq[int], totalCount: int): bool =
  ## Moves `chosenIndices`, an increasing list of indices into
  ## 0 ..< totalCount, to the next combination in lexicographic order.
  ## Returns false when it was already the last one.
  var position = chosenIndices.high
  while position >= 0 and
      chosenIndices[position] == totalCount - chosenIndices.len + position:
    position -= 1
  if position < 0:
    return false
  chosenIndices[position] += 1
  for laterPosition in position + 1 .. chosenIndices.high:
    chosenIndices[laterPosition] = chosenIndices[laterPosition - 1] + 1
  result = true

proc countOfSplits(totalCount, chosenCount: int): float =
  ## The binomial coefficient C(totalCount, chosenCount), in floating point
  ## since it can overflow an int.
  result = 1.0
  for step in 1 .. chosenCount:
    result = result * float(totalCount - chosenCount + step) / float(step)

proc splitByChosen(
    pooled: seq[float], chosenIndices: seq[int]
): tuple[first, second: NDArray[float]] =
  ## Splits `pooled` into the values at `chosenIndices` and the rest, each
  ## keeping the order of `pooled`.
  var isChosen = newSeq[bool](pooled.len)
  for index in chosenIndices:
    isChosen[index] = true
  var firstValues = newSeqOfCap[float](chosenIndices.len)
  var secondValues = newSeqOfCap[float](pooled.len - chosenIndices.len)
  for index in 0 ..< pooled.len:
    if isChosen[index]:
      firstValues.add(pooled[index])
    else:
      secondValues.add(pooled[index])
  result = (toNDArray(firstValues), toNDArray(secondValues))

proc permutationTest*[T: SomeNumber](
    first, second: NDArray[T],
    statistic: proc(first, second: NDArray[float]): float,
    permutationCount = 9999,
    alternative = twoSided,
): PermutationTestResult =
  ## Tests whether two independent samples come from the same distribution,
  ## by comparing `statistic(first, second)` with its value when the pooled
  ## values are reassigned to the two groups at random (group sizes kept).
  ## Like `scipy.stats.permutation_test` with
  ## `permutation_type="independent"`, with the same p-value definition.
  ##
  ## If the number of distinct ways to split the pooled values,
  ## C(first.size + second.size, first.size), is at most `permutationCount`,
  ## every split is tried and the p-value is exact. Otherwise
  ## `permutationCount` random splits are tried and the result is random.
  ##
  ## For `less`, small values of the statistic are evidence against the null
  ## hypothesis; for `greater`, large values.
  ##
  ## ```nim
  ## let meanDifference = proc(first, second: NDArray[float]): float =
  ##   mean(first) - mean(second)
  ## echo permutationTest(control, treated, meanDifference).pValue
  ## ```
  requireAtLeast(first, 1, "permutationTest")
  requireAtLeast(second, 1, "permutationTest")
  if permutationCount < 1:
    raise newException(
      ValueError, "permutationTest requires permutationCount of at least 1"
    )
  if hasNaN(first) or hasNaN(second):
    return PermutationTestResult()

  let firstValues = first.astype(float).toSeq()
  let secondValues = second.astype(float).toSeq()
  let pooled = firstValues & secondValues
  result.statistic = statistic(toNDArray(firstValues), toNDArray(secondValues))

  let distinctSplitCount = countOfSplits(pooled.len, firstValues.len)
  let isExact = distinctSplitCount <= float(permutationCount)
  var nullStatistics: seq[float]
  if isExact:
    var chosenIndices = newSeq[int](firstValues.len)
    for position in 0 ..< chosenIndices.len:
      chosenIndices[position] = position
    while true:
      let groups = splitByChosen(pooled, chosenIndices)
      nullStatistics.add(statistic(groups.first, groups.second))
      if not advanceCombination(chosenIndices, pooled.len):
        break
  else:
    var shuffledValues = pooled
    for permutationIndex in 0 ..< permutationCount:
      shuffle(shuffledValues)
      let groupOne = toNDArray(shuffledValues[0 ..< firstValues.len])
      let groupTwo = toNDArray(shuffledValues[firstValues.len .. ^1])
      nullStatistics.add(statistic(groupOne, groupTwo))

  result.nullDistribution = toNDArray(nullStatistics)
  result.pValue =
    permutationPValue(nullStatistics, result.statistic, alternative, isExact)

proc pairedPermutationTest*[T: SomeNumber](
    first, second: NDArray[T],
    statistic: proc(first, second: NDArray[float]): float,
    permutationCount = 9999,
    alternative = twoSided,
): PermutationTestResult =
  ## Tests whether paired measurements, such as the same subjects measured
  ## twice, are exchangeable within each pair, by comparing
  ## `statistic(first, second)` with its value when the two values of each
  ## pair are swapped at random. For a statistic of the differences
  ## `first - second` this is a sign-flip test. Like
  ## `scipy.stats.permutation_test` with `permutation_type="samples"`, with
  ## the same p-value definition.
  ##
  ## If 2^pairs is at most `permutationCount`, every combination of swaps is
  ## tried and the p-value is exact. Otherwise `permutationCount` random
  ## combinations are tried and the result is random.
  requirePairedValues(first, second, 1, "pairedPermutationTest")
  if permutationCount < 1:
    raise newException(
      ValueError, "pairedPermutationTest requires permutationCount of at least 1"
    )
  if hasNaN(first) or hasNaN(second):
    return PermutationTestResult()

  let firstValues = first.astype(float).toSeq()
  let secondValues = second.astype(float).toSeq()
  let pairCount = firstValues.len
  result.statistic = statistic(toNDArray(firstValues), toNDArray(secondValues))

  let isExact = pow(2.0, float(pairCount)) <= float(permutationCount)
  var nullStatistics: seq[float]
  var swappedFirst = newSeq[float](pairCount)
  var swappedSecond = newSeq[float](pairCount)
  if isExact:
    # Each bit of `swapPattern` says whether to swap one pair.
    for swapPattern in 0 ..< (1 shl pairCount):
      for pairIndex in 0 ..< pairCount:
        if ((swapPattern shr pairIndex) and 1) == 1:
          swappedFirst[pairIndex] = secondValues[pairIndex]
          swappedSecond[pairIndex] = firstValues[pairIndex]
        else:
          swappedFirst[pairIndex] = firstValues[pairIndex]
          swappedSecond[pairIndex] = secondValues[pairIndex]
      nullStatistics.add(statistic(toNDArray(swappedFirst), toNDArray(swappedSecond)))
  else:
    for permutationIndex in 0 ..< permutationCount:
      for pairIndex in 0 ..< pairCount:
        if rand(1) == 1:
          swappedFirst[pairIndex] = secondValues[pairIndex]
          swappedSecond[pairIndex] = firstValues[pairIndex]
        else:
          swappedFirst[pairIndex] = firstValues[pairIndex]
          swappedSecond[pairIndex] = secondValues[pairIndex]
      nullStatistics.add(statistic(toNDArray(swappedFirst), toNDArray(swappedSecond)))

  result.nullDistribution = toNDArray(nullStatistics)
  result.pValue =
    permutationPValue(nullStatistics, result.statistic, alternative, isExact)
