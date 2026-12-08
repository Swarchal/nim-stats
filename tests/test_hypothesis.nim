## Expected values were computed with scipy.stats.

import std/[math, strutils, unittest]
import num
import nimstats

let
  a = toNDArray(@[5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.1])
  b = toNDArray(@[4.8, 5.0, 4.6, 5.2, 4.9, 5.4, 4.7, 5.0])
  before = toNDArray(@[72.0, 75.5, 68.2, 80.1, 77.3, 70.0, 74.8])
  after = toNDArray(@[70.1, 74.0, 68.5, 77.2, 75.0, 69.1, 73.0])

proc closeTo(actual, expected: float, tolerance = 1e-10): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

proc matches(outcome: HypothesisTestResult, statistic, pValue: float): bool =
  closeTo(outcome.statistic, statistic) and closeTo(outcome.pValue, pValue)

suite "t-tests":
  test "one sample":
    let outcome = oneSampleTTest(a, 5.0)
    check matches(outcome, 3.569625885346298, 0.009101473008820858)
    check outcome.degreesOfFreedom == 7.0
    check matches(
      oneSampleTTest(a, 5.0, alternative = less), 3.569625885346298, 0.9954492634955896
    )

  test "independent (Welch)":
    let outcome = independentTTest(a, b)
    check matches(outcome, 3.3979545503505166, 0.006136127324251394)
    check closeTo(outcome.degreesOfFreedom, 10.757354877578999)
    check matches(
      independentTTest(a, b, alternative = greater),
      3.3979545503505166,
      0.003068063662125697,
    )

  test "independent (Student)":
    let outcome = independentTTest(a, b, equalVariance = true)
    check matches(outcome, 3.3979545503505166, 0.004330475075950895)
    check outcome.degreesOfFreedom == 14.0

  test "paired":
    let outcome = pairedTTest(before, after)
    check matches(outcome, 4.021102464922733, 0.006950130539117655)
    check outcome.degreesOfFreedom == 6.0

suite "chi-squared tests":
  test "goodness of fit":
    check matches(
      chiSquaredGoodnessOfFit(toNDArray(@[18, 22, 20, 25, 15])), 2.9, 0.5746972058298043
    )
    let observed = toNDArray(@[30, 14, 34, 45, 57, 20])
    let expected = toNDArray(@[20.0, 20.0, 30.0, 40.0, 60.0, 30.0])
    let outcome = chiSquaredGoodnessOfFit(observed, expected)
    check matches(outcome, 11.441666666666666, 0.04329313031580497)
    check outcome.degreesOfFreedom == 5.0

  test "expected frequencies":
    let expected = expectedFrequencies(toNDArray(@[@[12, 5], @[7, 15]]))
    check closeTo(expected[0, 0], 8.282051282051283)
    check closeTo(expected[1, 1], 11.282051282051283)

  test "independence":
    let outcome = chiSquaredIndependence(toNDArray(@[@[10, 20, 30], @[6, 9, 17]]))
    check matches(outcome, 0.27157465150403504, 0.873028283380073)
    check outcome.degreesOfFreedom == 2.0

  test "independence of a 2x2 table, with and without Yates' correction":
    let table = toNDArray(@[@[12, 5], @[7, 15]])
    check matches(chiSquaredIndependence(table), 4.322120391218687, 0.03762001663483994)
    check matches(
      chiSquaredIndependence(table, yatesCorrection = false),
      5.769596115958342,
      0.01630578158465016,
    )

suite "Mann-Whitney U":
  test "all alternatives":
    check matches(mannWhitneyU(a, b), 56.5, 0.011595567584338242)
    check matches(mannWhitneyU(a, b, alternative = less), 56.5, 0.995723149892306)
    check matches(mannWhitneyU(a, b, alternative = greater), 56.5, 0.005797783792169121)

suite "ANOVA":
  test "one way":
    let outcome = oneWayAnova(
      [
        toNDArray(@[5.1, 4.9, 6.2, 5.8]),
        toNDArray(@[4.8, 5.0, 4.6, 5.2, 4.9]),
        toNDArray(@[6.5, 6.1, 7.0]),
      ]
    )
    check closeTo(outcome.statistic, 13.190185546874995)
    check closeTo(outcome.pValue, 0.0021118378310379764)
    check outcome.betweenGroupsDegreesOfFreedom == 2.0
    check outcome.withinGroupsDegreesOfFreedom == 9.0

suite "correlation tests":
  test "pearson":
    check matches(
      pearsonTest(before, after), 0.9909836408920397, 1.4754716937688309e-05
    )
    check matches(
      pearsonTest(before, after, alternative = greater),
      0.9909836408920397,
      7.377358468844154e-06,
    )

  test "spearman":
    check matches(spearmanTest(a, b), -0.16766767666785626, 0.691465351646736)

suite "edge cases":
  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0, 4.0])
    check oneSampleTTest(withHole, 0.0).pValue.isNaN
    check independentTTest(withHole, a).statistic.isNaN
    check mannWhitneyU(withHole, a).pValue.isNaN
    check pearsonTest(withHole, withHole).pValue.isNaN
    check oneWayAnova([withHole, a]).pValue.isNaN

  test "invalid input raises ValueError":
    expect ValueError:
      discard oneSampleTTest(toNDArray(@[1.0]), 0.0)
    expect ValueError:
      discard pairedTTest(a, b[0 ..< 4])
    expect ValueError:
      discard chiSquaredGoodnessOfFit(toNDArray(@[10, 10]), toNDArray(@[5.0, 5.0]))
    expect ValueError:
      discard chiSquaredIndependence(toNDArray(@[1, 2, 3]))
    expect ValueError:
      discard oneWayAnova([a])

suite "review regressions":
  test "perfect correlation gives a p-value of zero, not NaN":
    let ranks = arange(1.0, 9.0)
    let monotonic = toNDArray(@[2.0, 4.0, 5.0, 9.0, 10.0, 11.0, 20.0, 30.0])
    let spearmanOutcome = spearmanTest(ranks, monotonic)
    check spearmanOutcome.statistic == 1.0
    check spearmanOutcome.pValue == 0.0
    for sampleSize in 3 .. 60:
      let x = arange(float(sampleSize)) * 0.37 + 1.0
      let pearsonOutcome = pearsonTest(x, x * 7.3 - 2.1)
      check closeTo(pearsonOutcome.statistic, 1.0)
      check pearsonOutcome.pValue < 1e-6

  test "an all-zero contingency table raises ValueError":
    expect ValueError:
      discard chiSquaredIndependence(zeros[int](2, 2))

  test "pairedTTest errors name pairedTTest":
    try:
      discard pairedTTest(toNDArray(@[1.0]), toNDArray(@[2.0]))
      check false
    except ValueError as error:
      check "pairedTTest" in error.msg
    expect ValueError:
      discard pairedTTest(toNDArray(@[1.0, 2.0, 3.0]), toNDArray(@[0.0, 1.0, 2.0]))

  test "mannWhitneyU handles millions of tied values without overflow":
    var first = full([1_100_000], 1)
    var second = full([1_100_000], 1)
    second[0] = 2
    let outcome = mannWhitneyU(first, second)
    check outcome.pValue > 0.0 and outcome.pValue <= 1.0

suite "rank tests":
  let
    exactDifferences = toNDArray(
      @[
        1.83, 0.50, 1.62, 2.48, 1.68, 1.88, 1.55, 3.06, 1.30, -0.4, 0.21, -1.1, 0.77,
        2.2, -0.3,
      ]
    )
    smallTiedDifferences = toNDArray(@[1.0, 2.0, 2.0, -3.0, 4.0, 0.0, 5.0, -2.0])
  var largeTiedDifferences, bigDifferences: seq[float]
  for index in 0 ..< 30:
    largeTiedDifferences.add(float(index mod 7) - 2.0)
  for index in 0 ..< 60:
    bigDifferences.add(float((index * 37) mod 101) / 10.0 - 4.0)

  test "wilcoxon signed-rank, exact":
    check matches(wilcoxonSignedRank(exactDifferences), 11.0, 0.00335693359375)
    check matches(
      wilcoxonSignedRank(exactDifferences, alternative = less), 109.0, 0.998687744140625
    )
    check matches(
      wilcoxonSignedRank(exactDifferences, alternative = greater),
      109.0,
      0.001678466796875,
    )

  test "wilcoxon signed-rank, small sample with ties and a zero":
    check matches(wilcoxonSignedRank(smallTiedDifferences), 8.0, 0.359375)
    check matches(
      wilcoxonSignedRank(smallTiedDifferences, alternative = less), 20.0, 0.8515625
    )
    check matches(
      wilcoxonSignedRank(smallTiedDifferences, alternative = greater), 20.0, 0.1796875
    )

  test "wilcoxon signed-rank, normal approximation":
    let tied = toNDArray(largeTiedDifferences)
    check matches(wilcoxonSignedRank(tied), 95.0, 0.038799091136863945)
    check matches(
      wilcoxonSignedRank(tied, alternative = greater), 256.0, 0.019399545568431972
    )
    let big = toNDArray(bigDifferences)
    check matches(wilcoxonSignedRank(big), 582.5, 0.022410589472261096)
    check matches(
      wilcoxonSignedRank(big, alternative = less), 1187.5, 0.9887947052638695
    )

  test "wilcoxon signed-rank, paired samples":
    let first = toNDArray(@[125, 115, 130, 140, 140, 115, 140, 125, 140, 135])
    let second = toNDArray(@[110, 122, 125, 120, 140, 124, 123, 137, 135, 145])
    check matches(wilcoxonSignedRank(first, second), 18.0, 0.6328125)

  test "wilcoxon signed-rank errors":
    expect ValueError:
      discard wilcoxonSignedRank(zeros[float](5))
    expect ValueError:
      discard wilcoxonSignedRank(toNDArray(@[1.0, 2.0]), toNDArray(@[1.0]))
    check wilcoxonSignedRank(toNDArray(@[1.0, NaN])).pValue.isNaN

  test "kruskal-wallis":
    let outcome = kruskalWallis(
      [
        toNDArray(@[2.9, 3.0, 2.5, 2.6, 3.2]),
        toNDArray(@[3.8, 2.7, 4.0, 2.4]),
        toNDArray(@[2.8, 3.4, 3.7, 2.2, 2.0]),
      ]
    )
    check matches(outcome, 0.7714285714285722, 0.6799647735788936)
    check outcome.degreesOfFreedom == 2.0
    let tied = kruskalWallis(
      [
        toNDArray(@[1, 2, 2, 3, 3, 3]),
        toNDArray(@[3, 4, 4, 5]),
        toNDArray(@[1, 1, 2, 5, 6, 6, 6]),
      ]
    )
    check matches(tied, 2.976190476190474, 0.22580234588707407)

  test "kruskal-wallis errors":
    expect ValueError:
      discard kruskalWallis([toNDArray(@[1.0, 2.0])])
    expect ValueError:
      discard kruskalWallis([full([3], 2.0), full([4], 2.0)])

suite "p-value adjustment":
  let pValues = toNDArray(@[0.01, 0.04, 0.03, 0.005, 0.5, 0.2, 0.04])

  proc allClose(actual: NDArray[float], expected: seq[float]): bool =
    result = actual.size == expected.len
    for index, value in actual.toSeq():
      result = result and closeTo(value, expected[index])

  test "match statsmodels":
    check allClose(
      adjustPValues(pValues, bonferroni), @[0.07, 0.28, 0.21, 0.035, 1.0, 1.0, 0.28]
    )
    check allClose(
      adjustPValues(pValues, holm), @[0.06, 0.16, 0.15, 0.035, 0.5, 0.4, 0.16]
    )
    check allClose(
      adjustPValues(pValues, benjaminiHochberg),
      @[0.035, 0.056, 0.056, 0.035, 0.5, 0.23333333333333336, 0.056],
    )

  test "keep shape, propagate NaN, reject invalid p-values":
    let grid = toNDArray(@[0.01, 0.02, 0.03, 0.04]).reshape(2, 2)
    check adjustPValues(grid, holm).shape == @[2, 2]
    check adjustPValues(toNDArray(@[0.1, NaN]), holm).hasNaN
    expect ValueError:
      discard adjustPValues(toNDArray(@[0.1, 1.5]), bonferroni)

suite "kendall tau test":
  let
    x = toNDArray(@[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = toNDArray(@[2.1, 3.9, 6.2, 7.8, 5.0, 12.1, 14.0, 13.5])
    xWithTies = toNDArray(@[1, 2, 2, 3, 4, 4, 4, 5])
    yWithTies = toNDArray(@[3, 1, 2, 2, 5, 6, 6, 4])

  test "exact without ties":
    check matches(kendallTauTest(x, y), 0.7857142857142856, 0.005505952380952381)
    check matches(
      kendallTauTest(x, y, alternative = less), 0.7857142857142856, 0.9991319444444444
    )
    check matches(
      kendallTauTest(x, y, alternative = greater),
      0.7857142857142856,
      0.0027529761904761907,
    )

  test "normal approximation with ties or many values":
    check matches(
      kendallTauTest(xWithTies, yWithTies), 0.4403524229639897, 0.15195608732687346
    )
    check matches(
      kendallTauTest(xWithTies, yWithTies, alternative = greater),
      0.4403524229639897,
      0.07597804366343673,
    )
    var bigX, bigY: seq[float]
    for index in 0 ..< 60:
      bigX.add(float((index * 37) mod 101) / 10.0)
      bigY.add(float((index * 37) mod 101) / 10.0 + float((index * 13) mod 17))
    check matches(
      kendallTauTest(toNDArray(bigX), toNDArray(bigY)),
      0.33785310734463275,
      0.00013673493106214859,
    )

  test "exact for a large sample with one discordant pair":
    var shifted: seq[int]
    for value in 1 ..< 200:
      shifted.add(value)
    shifted.add(0)
    let outcome = kendallTauTest(arange(200), toNDArray(shifted))
    check closeTo(outcome.statistic, 0.98)
    check closeTo(outcome.pValue, 2.3026298420822202e-94)

suite "exact mann-whitney":
  let
    small = toNDArray(@[1.1, 3.4, 2.2, 5.6, 4.0])
    large = toNDArray(@[6.1, 7.3, 2.9, 8.8, 9.0, 7.7, 10.2, 5.9, 6.6, 12.0, 11.1, 4.4])

  test "matches scipy's exact method":
    check matches(mannWhitneyU(small, large), 4.0, 0.0038784744667097605)
    check matches(
      mannWhitneyU(small, large, alternative = less), 4.0, 0.0019392372333548802
    )
    check matches(
      mannWhitneyU(small, large, alternative = greater), 4.0, 0.998868778280543
    )

  test "keeps precision far into the tail":
    var farAbove: seq[float]
    for value in 0 ..< 300:
      farAbove.add(float(value) + 100.0)
    let outcome = mannWhitneyU(arange(1, 8).astype(float), toNDArray(farAbove))
    check matches(outcome, 0.0, 4.201566484934038e-14)

suite "equal variance tests":
  let groups = [
    toNDArray(@[8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99]),
    toNDArray(@[8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05]),
    toNDArray(@[8.95, 9.12, 8.95, 8.85, 9.03, 8.84, 9.07, 8.98, 8.86, 8.98]),
  ]

  test "levene":
    let outcome = leveneTest(groups)
    check closeTo(outcome.statistic, 7.584952754501659)
    check closeTo(outcome.pValue, 0.002431505967249677)
    let meanOutcome = leveneTest(groups, center = meanCenter)
    check closeTo(meanOutcome.statistic, 7.905194483442054)
    check closeTo(meanOutcome.pValue, 0.001983795817472729)

  test "bartlett":
    let outcome = bartlettTest(groups)
    check matches(outcome, 22.789434813726768, 1.1254782518834628e-05)
    check outcome.degreesOfFreedom == 2.0

  test "errors":
    expect ValueError:
      discard leveneTest([full([3], 1.0), full([4], 2.0)])
    expect ValueError:
      discard bartlettTest([toNDArray(@[1.0, 2.0]), full([3], 2.0)])

suite "kolmogorov-smirnov":
  let sample =
    toNDArray(@[0.61, -1.2, 0.33, 1.9, -0.45, 0.08, 2.4, -0.9, 0.15, 0.72, -2.1, 1.1])
  let standardNormalCdf = proc(value: float): float =
    normalCdf(value)

  test "one sample":
    check matches(
      kolmogorovSmirnovTest(sample, standardNormalCdf),
      0.19854803868065413,
      0.6618361128722019,
    )
    check matches(
      kolmogorovSmirnovTest(sample, standardNormalCdf, alternative = less),
      0.19854803868065413,
      0.34346628784788674,
    )
    let shiftedNormalCdf = proc(value: float): float =
      normalCdf(value, 0.5, 1.5)
    check matches(
      kolmogorovSmirnovTest(sample, shiftedNormalCdf, alternative = greater),
      0.1916975650843883,
      0.36793801722171576,
    )

  test "two samples":
    let first = toNDArray(@[8.88, 9.12, 9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99])
    let second =
      toNDArray(@[8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05])
    check matches(twoSampleKolmogorovSmirnov(first, second), 0.5, 0.16782134274394334)
    let larger =
      toNDArray(@[6.1, 7.3, 2.9, 8.8, 9.0, 7.7, 10.2, 5.9, 6.6, 12.0, 11.1, 4.4])
    check matches(
      twoSampleKolmogorovSmirnov(sample, larger), 1.0, 7.396023010506791e-07
    )
    check matches(
      twoSampleKolmogorovSmirnov(sample, larger, alternative = less), 0.0, 1.0
    )
    check matches(
      twoSampleKolmogorovSmirnov(sample, larger, alternative = greater),
      1.0,
      3.698011505253394e-07,
    )

  test "two samples with ties and a tiny p-value":
    check matches(
      twoSampleKolmogorovSmirnov(
        toNDArray(@[1, 2, 2, 3, 3, 3, 4]), toNDArray(@[2, 3, 4, 4, 5, 5])
      ),
      0.5238095238095237,
      0.2773892773892773,
    )
    let farOutcome = twoSampleKolmogorovSmirnov(
      arange(40).astype(float), arange(55).astype(float) + 30.5
    )
    check matches(farOutcome, 0.8363636363636364, 4.0743880316348034e-17)

suite "shapiro-wilk":
  test "matches scipy for small and larger samples":
    check matches(
      shapiroWilk(
        toNDArray(
          @[0.61, -1.2, 0.33, 1.9, -0.45, 0.08, 2.4, -0.9, 0.15, 0.72, -2.1, 1.1]
        )
      ),
      0.9878280638685174,
      0.9990432789743318,
    )
    check matches(
      shapiroWilk(toNDArray(@[1.0, 2.0, 4.0])), 0.9642857142857144, 0.6368868450289701
    )
    check matches(
      shapiroWilk(toNDArray(@[2.0, 3.1, 3.3, 4.8, 9.5])),
      0.8380506100665709,
      0.15960520187334215,
    )
    check matches(
      shapiroWilk(
        toNDArray(@[8.88, 8.95, 9.29, 9.44, 9.15, 9.58, 8.36, 9.18, 8.67, 9.05])
      ),
      0.9791602702725006,
      0.9605158717611442,
    )

  test "detects non-normal data":
    var skewed: seq[float]
    for value in [
      0.61, -1.2, 0.33, 1.9, -0.45, 0.08, 2.4, -0.9, 0.15, 0.72, -2.1, 1.1, 8.88, 9.12,
      9.04, 8.98, 9.00, 9.08, 9.01, 8.85, 9.06, 8.99, 8.88, 8.95, 9.29, 9.44, 9.15,
      9.58, 8.36, 9.18, 8.67, 9.05,
    ]:
      skewed.add(exp(value))
    check matches(
      shapiroWilk(toNDArray(skewed)), 0.8393067637158442, 0.00024548346000047375
    )

  test "errors":
    expect ValueError:
      discard shapiroWilk(toNDArray(@[1.0, 2.0]))
    expect ValueError:
      discard shapiroWilk(full([5], 3.0))

suite "fisher exact":
  proc table(topLeft, topRight, bottomLeft, bottomRight: int): NDArray[int] =
    toNDArray(@[topLeft, topRight, bottomLeft, bottomRight]).reshape(2, 2)

  test "matches scipy":
    check matches(fisherExact(table(8, 2, 1, 5)), 20.0, 0.034965034965034975)
    check matches(
      fisherExact(table(8, 2, 1, 5), alternative = less), 20.0, 0.9991258741258742
    )
    check matches(
      fisherExact(table(8, 2, 1, 5), alternative = greater), 20.0, 0.024475524475524483
    )
    check matches(fisherExact(table(3, 1, 1, 3)), 9.0, 0.48571428571428565)
    check matches(
      fisherExact(table(20, 15, 30, 40)), 1.7777777777777777, 0.21444942515316212
    )
    check matches(
      fisherExact(table(20, 15, 30, 40), alternative = greater),
      1.7777777777777777,
      0.12010216374727162,
    )
    check matches(
      fisherExact(table(1, 9, 11, 3)), 0.030303030303030304, 0.0027594561852200836
    )
    check matches(
      fisherExact(table(2, 7, 8, 2), alternative = less),
      0.07142857142857142,
      0.01852172595206651,
    )
    check matches(fisherExact(table(0, 5, 5, 0)), 0.0, 0.007936507936507938)

  test "edge cases":
    let perfect = fisherExact(table(10, 0, 0, 10))
    check perfect.statistic == Inf
    check closeTo(perfect.pValue, 1.082508822446903e-05)
    let emptyRow = fisherExact(table(0, 0, 3, 4))
    check emptyRow.statistic.isNaN
    check emptyRow.pValue == 1.0
    expect ValueError:
      discard fisherExact(table(1, -1, 2, 3))

suite "result defaults":
  test "fields a test does not set stay NaN":
    check mannWhitneyU(toNDArray(@[1.0, 2.0, 3.0]), toNDArray(@[4.0, 5.0])).degreesOfFreedom.isNaN
    check shapiroWilk(toNDArray(@[1.0, 2.0, 4.0])).degreesOfFreedom.isNaN
