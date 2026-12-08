## Results here are random, so they cannot match scipy exactly. Reference
## values were computed with scipy.stats (scipy's bootstrap with 200000
## resamples; permutation tests enumerated exactly).

import std/[math, unittest]
import num
import nimstats

const largeSampleSize = 100_000

proc meanOf(values: NDArray[float]): float =
  mean(values)

proc differenceOfMeans(first, second: NDArray[float]): float =
  mean(first) - mean(second)

proc meanOfDifferences(first, second: NDArray[float]): float =
  mean(first - second)

proc checkMoments(draws: NDArray[float], expectedMean, expectedVariance: float) =
  ## Checks that the sample mean and variance are within 5 standard errors
  ## of the expected values.
  let sampleSize = float(draws.size)
  let sampleMean = mean(draws)
  let sampleVariance = variance(draws, ddof = 1)
  check abs(sampleMean - expectedMean) < 5.0 * sqrt(expectedVariance / sampleSize)
  # The standard error of the variance, estimated from the squared deviations.
  let squaredDeviations = (draws - sampleMean) * (draws - sampleMean)
  let varianceStandardError = sqrt(variance(squaredDeviations) / sampleSize)
  check abs(sampleVariance - expectedVariance) < 5.0 * varianceStandardError

proc kolmogorovSmirnovDistance(
    draws: NDArray[float], cdf: proc(value: float): float
): float =
  ## The largest gap between the empirical cdf of `draws` and `cdf`.
  let sortedDraws = sortedArray(draws).toSeq()
  let sampleSize = float(sortedDraws.len)
  for index, value in sortedDraws:
    let expected = cdf(value)
    result = max(result, abs(float(index + 1) / sampleSize - expected))
    result = max(result, abs(expected - float(index) / sampleSize))

# At the 0.1% level the Kolmogorov-Smirnov critical distance is 1.95 / sqrt(n).
const ksSampleSize = 20_000
let ksCriticalDistance = 1.95 / sqrt(float(ksSampleSize))

suite "random samples":
  test "reproducible under seed":
    seed(12345)
    let firstGammas = gammaSample(50, shape = 2.5)
    let firstPoissons = poissonSample(50, rate = 3.0)
    seed(12345)
    check gammaSample(50, shape = 2.5) == firstGammas
    check poissonSample(50, rate = 3.0) == firstPoissons
    seed(12345)
    let normals = normalSample(20)
    check normalSample(20) != normals

  test "moments of continuous distributions":
    seed(1)
    checkMoments(normalSample(largeSampleSize, 3.0, 2.0), 3.0, 4.0)
    checkMoments(studentTSample(largeSampleSize, 10.0), 0.0, 10.0 / 8.0)
    checkMoments(chiSquaredSample(largeSampleSize, 4.0), 4.0, 8.0)
    let numeratorDf = 5.0
    let denominatorDf = 20.0
    let fVariance =
      2.0 * denominatorDf * denominatorDf * (numeratorDf + denominatorDf - 2.0) / (
        numeratorDf * (denominatorDf - 2.0) * (denominatorDf - 2.0) *
        (denominatorDf - 4.0)
      )
    checkMoments(
      fSample(largeSampleSize, numeratorDf, denominatorDf),
      denominatorDf / (denominatorDf - 2.0),
      fVariance,
    )
    checkMoments(gammaSample(largeSampleSize, 2.5, 3.0), 7.5, 22.5)
    checkMoments(gammaSample(largeSampleSize, 0.4), 0.4, 0.4)
    checkMoments(betaSample(largeSampleSize, 2.0, 5.0), 2.0 / 7.0, 10.0 / (49.0 * 8.0))
    checkMoments(uniformSample(largeSampleSize, -1.0, 3.0), 1.0, 16.0 / 12.0)
    checkMoments(exponentialSample(largeSampleSize, 2.0), 0.5, 0.25)

  test "moments of discrete distributions":
    seed(2)
    checkMoments(binomialSample(largeSampleSize, 20, 0.3).astype(float), 6.0, 4.2)
    checkMoments(poissonSample(largeSampleSize, 4.5).astype(float), 4.5, 4.5)
    checkMoments(poissonSample(largeSampleSize, 250.0).astype(float), 250.0, 250.0)

  test "edge cases of discrete distributions":
    check binomialSample(10, 7, 0.0).toSeq() == newSeq[int](10)
    check binomialSample(10, 7, 1.0).toSeq() == @[7, 7, 7, 7, 7, 7, 7, 7, 7, 7]
    check poissonSample(10, 0.0).toSeq() == newSeq[int](10)
    check normalSample(0).size == 0

  test "Kolmogorov-Smirnov distance to the cdf":
    seed(3)
    let gammaCdfAt = proc(value: float): float =
      gammaCdf(value, 0.7, 2.0)
    check kolmogorovSmirnovDistance(gammaSample(ksSampleSize, 0.7, 2.0), gammaCdfAt) <
      ksCriticalDistance
    let betaCdfAt = proc(value: float): float =
      betaCdf(value, 0.5, 3.0)
    check kolmogorovSmirnovDistance(betaSample(ksSampleSize, 0.5, 3.0), betaCdfAt) <
      ksCriticalDistance
    let studentTCdfAt = proc(value: float): float =
      studentTCdf(value, 3.0)
    check kolmogorovSmirnovDistance(studentTSample(ksSampleSize, 3.0), studentTCdfAt) <
      ksCriticalDistance
    let fCdfAt = proc(value: float): float =
      fCdf(value, 3.0, 7.0)
    check kolmogorovSmirnovDistance(fSample(ksSampleSize, 3.0, 7.0), fCdfAt) <
      ksCriticalDistance

  test "invalid parameters":
    expect ValueError:
      discard normalSample(-1)
    expect ValueError:
      discard normalSample(5, standardDeviation = 0.0)
    expect ValueError:
      discard gammaSample(5, shape = NaN)
    expect ValueError:
      discard uniformSample(5, 2.0, 1.0)
    expect ValueError:
      discard binomialSample(5, 10, 1.5)
    expect ValueError:
      discard poissonSample(5, -1.0)

let normalData = toNDArray(
  @[
    4.62, 5.31, 3.87, 6.05, 5.48, 4.93, 5.76, 4.21, 5.12, 6.38, 4.55, 5.02, 5.89, 3.98,
    5.27, 4.71, 5.64, 4.38, 5.95, 5.09, 4.84, 5.43, 6.12, 4.47, 5.18, 4.99, 5.71, 4.26,
    5.36, 5.57,
  ]
)
let skewedData =
  toNDArray(@[0.3, 0.5, 0.7, 0.8, 1.1, 1.2, 1.6, 2.1, 2.9, 4.4, 7.8, 12.5])

suite "bootstrap confidence intervals":
  test "mean of a normal sample is close to the t-interval":
    seed(4)
    let interval = bootstrapConfidenceInterval(normalData, meanOf)
    # scipy.stats.t.interval: (4.892006152337535, 5.383993847662467)
    check abs(interval.lower - 4.892006152337535) < 0.03
    check abs(interval.upper - 5.383993847662467) < 0.03
    # scipy.stats.sem: 0.12027688362953283
    check abs(interval.standardError - 0.12027688362953283) < 0.01

  test "matches scipy's methods on skewed data":
    seed(5)
    let percentileResult =
      bootstrapConfidenceInterval(skewedData, meanOf, resampleCount = 50_000)
    check abs(percentileResult.lower - 1.2750000000000001) < 0.1
    check abs(percentileResult.upper - 5.191666666666667) < 0.15
    check abs(percentileResult.standardError - 1.0142398377779522) < 0.03
    let basicResult = bootstrapConfidenceInterval(
      skewedData, meanOf, resampleCount = 50_000, intervalMethod = basicInterval
    )
    check abs(basicResult.lower - 0.791666666666667) < 0.15
    check abs(basicResult.upper - 4.708333333333334) < 0.1
    let bcaInterval = bootstrapConfidenceInterval(
      skewedData,
      meanOf,
      resampleCount = 50_000,
      intervalMethod = biasCorrectedAcceleratedInterval,
    )
    check abs(bcaInterval.lower - 1.541666666666667) < 0.1
    check abs(bcaInterval.upper - 5.966666666666668) < 0.2

  test "reproducible under seed":
    seed(6)
    let first = bootstrapConfidenceInterval(skewedData, meanOf, resampleCount = 500)
    seed(6)
    let second = bootstrapConfidenceInterval(skewedData, meanOf, resampleCount = 500)
    check first == second

  test "NaN and invalid input":
    let withNaN = toNDArray(@[1.0, NaN, 3.0])
    check bootstrapConfidenceInterval(withNaN, meanOf).lower.isNaN
    check bootstrapConfidenceInterval(withNaN, meanOf).standardError.isNaN
    let constant = toNDArray(@[2.0, 2.0, 2.0, 2.0])
    let degenerate = bootstrapConfidenceInterval(
      constant,
      meanOf,
      resampleCount = 100,
      intervalMethod = biasCorrectedAcceleratedInterval,
    )
    check degenerate.lower.isNaN and degenerate.upper.isNaN
    expect ValueError:
      discard bootstrapConfidenceInterval(toNDArray(@[1.0]), meanOf)
    expect ValueError:
      discard bootstrapConfidenceInterval(normalData, meanOf, confidenceLevel = 1.0)
    expect ValueError:
      discard bootstrapConfidenceInterval(normalData, meanOf, resampleCount = 0)

let
  firstGroup = toNDArray(@[12.1, 14.3, 11.8, 15.2, 13.7, 12.9, 14.8, 13.1, 15.6, 12.4])
  secondGroup =
    toNDArray(@[11.2, 12.8, 10.9, 13.1, 11.7, 12.2, 10.5, 12.6, 11.9, 13.4, 11.1, 12.0])
  smallFirst = toNDArray(@[3.1, 4.5, 2.8, 5.0])
  smallSecond = toNDArray(@[2.2, 1.9, 3.0, 2.5, 1.4])
  pairedBefore = toNDArray(@[72.0, 75.5, 68.2, 80.1, 77.3, 70.0, 74.8, 69.4])
  pairedAfter = toNDArray(@[70.1, 74.0, 68.5, 77.2, 75.0, 69.1, 73.0, 70.2])
  longBefore = toNDArray(
    @[
      10.2, 11.5, 9.8, 12.1, 10.9, 11.3, 10.4, 12.6, 9.5, 11.8, 10.7, 11.1, 10.0, 12.3,
      11.6,
    ]
  )
  longAfter = toNDArray(
    @[
      10.0, 11.9, 9.1, 11.5, 10.3, 11.4, 9.8, 12.0, 9.7, 11.0, 10.1, 10.8, 10.2, 11.6,
      11.0,
    ]
  )

suite "permutation tests":
  test "independent, randomised, close to scipy's exact p-value":
    seed(7)
    let twoSidedOutcome = permutationTest(firstGroup, secondGroup, differenceOfMeans)
    check abs(twoSidedOutcome.statistic - 1.6399999999999988) < 1e-12
    check twoSidedOutcome.nullDistribution.size == 9999
    check abs(twoSidedOutcome.pValue - 0.0036434154081212903) < 0.01
    let lessOutcome =
      permutationTest(firstGroup, secondGroup, differenceOfMeans, alternative = less)
    check abs(lessOutcome.pValue - 0.9984056191486532) < 0.01
    let greaterOutcome =
      permutationTest(firstGroup, secondGroup, differenceOfMeans, alternative = greater)
    check abs(greaterOutcome.pValue - 0.0018217077040606452) < 0.01
    # The +1 in a randomised test keeps the p-value above zero.
    check greaterOutcome.pValue >= 1.0 / 10_000.0

  test "independent, exact enumeration matches scipy":
    let twoSidedOutcome = permutationTest(smallFirst, smallSecond, differenceOfMeans)
    check twoSidedOutcome.nullDistribution.size == 126
    check abs(twoSidedOutcome.pValue - 0.031746031746031744) < 1e-12
    check abs(
      permutationTest(smallFirst, smallSecond, differenceOfMeans, alternative = less).pValue -
        0.9920634920634921
    ) < 1e-12
    check abs(
      permutationTest(smallFirst, smallSecond, differenceOfMeans, alternative = greater).pValue -
        0.015873015873015872
    ) < 1e-12

  test "paired, exact enumeration matches scipy":
    let twoSidedOutcome =
      pairedPermutationTest(pairedBefore, pairedAfter, meanOfDifferences)
    check twoSidedOutcome.nullDistribution.size == 256
    check abs(twoSidedOutcome.pValue - 0.0390625) < 1e-12
    check abs(
      pairedPermutationTest(
        pairedBefore, pairedAfter, meanOfDifferences, alternative = less
      ).pValue - 0.984375
    ) < 1e-12
    check abs(
      pairedPermutationTest(
        pairedBefore, pairedAfter, meanOfDifferences, alternative = greater
      ).pValue - 0.01953125
    ) < 1e-12

  test "paired, randomised, close to scipy's exact p-value":
    seed(8)
    let twoSidedOutcome =
      pairedPermutationTest(longBefore, longAfter, meanOfDifferences)
    check twoSidedOutcome.nullDistribution.size == 9999
    check abs(twoSidedOutcome.pValue - 0.007080078125) < 0.01
    let greaterOutcome = pairedPermutationTest(
      longBefore, longAfter, meanOfDifferences, alternative = greater
    )
    check abs(greaterOutcome.pValue - 0.0035400390625) < 0.01

  test "reproducible under seed":
    seed(9)
    let first = permutationTest(firstGroup, secondGroup, differenceOfMeans, 500)
    seed(9)
    let second = permutationTest(firstGroup, secondGroup, differenceOfMeans, 500)
    check first.pValue == second.pValue
    check first.nullDistribution == second.nullDistribution

  test "NaN and invalid input":
    let withNaN = toNDArray(@[1.0, NaN, 3.0])
    check permutationTest(withNaN, smallSecond, differenceOfMeans).pValue.isNaN
    check pairedPermutationTest(withNaN, withNaN, meanOfDifferences).statistic.isNaN
    expect ValueError:
      discard permutationTest(newNDArray[float](0), smallSecond, differenceOfMeans)
    expect ValueError:
      discard pairedPermutationTest(smallFirst, smallSecond, meanOfDifferences)
    expect ValueError:
      discard permutationTest(smallFirst, smallSecond, differenceOfMeans, 0)
