## Expected values were computed with scipy.stats.

import std/[math, unittest]
import num
import nimstats

let
  x = toNDArray(@[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  y = toNDArray(@[2.1, 3.9, 6.2, 7.8, 5.0, 12.1, 14.0, 13.5])
  xWithTies = toNDArray(@[1, 2, 2, 3, 4, 4, 4, 5])
  yWithTies = toNDArray(@[3, 1, 2, 2, 5, 6, 6, 4])

proc closeTo(actual, expected: float): bool =
  abs(actual - expected) < 1e-12

suite "correlation":
  test "spearman":
    check closeTo(spearmanCorrelation(x, y), 0.9047619047619048)
    check closeTo(spearmanCorrelation(xWithTies, yWithTies), 0.6647116801916952)

  test "kendall tau-b":
    check closeTo(kendallTau(x, y), 0.7857142857142856)
    check closeTo(kendallTau(xWithTies, yWithTies), 0.4403524229639897)

  test "constant input gives NaN, as in num's corr and scipy":
    let constant = toNDArray(@[1.0, 1.0, 1.0])
    let increasing = toNDArray(@[1.0, 2.0, 3.0])
    check kendallTau(constant, increasing).isNaN
    check spearmanCorrelation(constant, increasing).isNaN
    check kendallTauTest(constant, increasing).pValue.isNaN
    check spearmanTest(constant, increasing).pValue.isNaN

  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0])
    check spearmanCorrelation(withHole, withHole).isNaN
    check kendallTau(withHole, withHole).isNaN

  test "invalid input raises ValueError":
    expect ValueError:
      discard kendallTau(toNDArray(@[1.0, 2.0]), toNDArray(@[1.0]))
    expect ValueError:
      discard spearmanCorrelation(toNDArray(@[1.0]), toNDArray(@[1.0]))
