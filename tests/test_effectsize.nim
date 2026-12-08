## Expected values were computed in Python (scipy 1.18, pingouin 0.7):
## - cohensD: pooled-SD formula, equal to
##   `pingouin.compute_effsize(a, b, eftype="cohen")` (1.7096761243698235);
##   one-sample, equal to `pingouin.compute_effsize(a, 5.0, eftype="cohen")`
## - hedgesG: d * exp(gammaln(df/2) - log(sqrt(df/2)) - gammaln((df-1)/2))
##   with scipy.special.gammaln. pingouin's approximate correction gives
##   1.628262975590308 for the same data.
## - etaSquared: SS between / SS total, equal to the n2 column of
##   `pingouin.anova` (0.8576548899129545)
## - rankBiserialCorrelation: 2 * U1 / (n1 * n2) - 1 with U1 from
##   `scipy.stats.mannwhitneyu`, equal to the RBC column of `pingouin.mwu`

import std/[math, unittest]
import num
import nimstats

let
  a = toNDArray(@[5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.1])
  b = toNDArray(@[4.8, 5.0, 4.6, 5.2, 4.9, 5.4, 4.7, 5.0, 5.3, 4.4])
  groups = [
    toNDArray(@[3.1, 2.8, 3.6, 3.3]),
    toNDArray(@[4.0, 4.4, 3.9, 4.6, 4.1]),
    toNDArray(@[2.5, 2.9, 2.2]),
  ]

proc closeTo(actual, expected: float, tolerance = 1e-10): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

suite "Cohen's d and Hedges' g":
  test "two samples":
    check closeTo(cohensD(a, b), 1.7096761243698235)
    check closeTo(cohensD(b, a), -1.7096761243698235)

  test "one sample":
    check closeTo(cohensD(a, 5.0), 1.2620533349137002)

  test "Hedges' g (exact correction)":
    check closeTo(hedgesG(a, b), 1.6280456457046064)

  test "integer input":
    let first = toNDArray(@[1, 2, 3, 4])
    let second = toNDArray(@[3, 4, 5, 6])
    check closeTo(cohensD(first, second), -2.0 / sqrt(5.0 / 3.0))

suite "eta squared":
  test "three groups":
    check closeTo(etaSquared(groups), 0.8576548899129542)

  test "identical group means give zero":
    check etaSquared([toNDArray(@[1.0, 3.0]), toNDArray(@[0.0, 4.0])]) == 0.0

suite "rank-biserial correlation":
  test "no ties":
    check closeTo(rankBiserialCorrelation(a, b), 0.75)
    check closeTo(rankBiserialCorrelation(b, a), -0.75)

  test "ties":
    let first = toNDArray(@[1.0, 2.0, 2.0, 3.0])
    let second = toNDArray(@[2.0, 3.0, 4.0, 4.0, 5.0])
    check closeTo(rankBiserialCorrelation(first, second), -0.75)

  test "complete separation and all equal":
    check rankBiserialCorrelation(toNDArray(@[5, 6]), toNDArray(@[1, 2, 3])) == 1.0
    check rankBiserialCorrelation(full([3], 1.0), full([2], 1.0)) == 0.0

suite "edge cases":
  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0])
    check cohensD(withHole, b).isNaN
    check cohensD(withHole, 0.0).isNaN
    check hedgesG(a, withHole).isNaN
    check etaSquared([withHole, a]).isNaN
    check rankBiserialCorrelation(withHole, a).isNaN

  test "invalid input":
    expect ValueError:
      discard cohensD(toNDArray(@[1.0]), b)
    expect ValueError:
      discard cohensD(full([3], 1.0), full([4], 1.0))
    expect ValueError:
      discard cohensD(full([3], 1.0), 0.0)
    expect ValueError:
      discard hedgesG(full([3], 1.0), full([4], 1.0))
    expect ValueError:
      discard etaSquared([a])
    expect ValueError:
      discard etaSquared([full([2], 1.0), full([3], 1.0)])
    expect ValueError:
      discard rankBiserialCorrelation(toNDArray(newSeq[float]()), a)
