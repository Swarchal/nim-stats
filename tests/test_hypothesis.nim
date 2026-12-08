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
