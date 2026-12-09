## Expected values were computed with scipy.stats.

import std/[math, unittest]
import num
import nimstats

let data = toNDArray(@[2.5, 3.1, 4.7, 1.2, 9.8, 3.1, 5.5, 6.0, 3.1, 7.4])

proc closeTo(actual, expected: float): bool =
  abs(actual - expected) <= 1e-12 * max(1.0, abs(expected))

suite "descriptive":
  test "medianAbsoluteDeviation":
    check closeTo(medianAbsoluteDeviation(data), 1.5)
    # Works on any shape, and on integers.
    check medianAbsoluteDeviation(arange(12).reshape(3, 4)) == 3.0

  test "mode":
    check mode(data) == 3.1
    check mode(toNDArray(@[4, 1, 4, 2])) == 4
    check multimode(toNDArray(@[1.0, 2.0, 2.0, 1.0, 3.0])) == toNDArray(@[1.0, 2.0])

  test "means":
    let weights = toNDArray(@[4.0, 3.0, 2.0, 1.0])
    check closeTo(weightedMean(toNDArray(@[1.0, 2.0, 3.0, 4.0]), weights), 2.0)
    check closeTo(geometricMean(data), 3.9831585413781747)
    check closeTo(harmonicMean(data), 3.333886729402771)
    check closeTo(trimmedMean(data, 0.1), 4.425)
    check closeTo(trimmedMean(data, 0.25), 4.25)
    check closeTo(trimmedMean(data, 0.0), mean(data))

  test "shape statistics":
    check closeTo(skewness(data), 0.674940786862238)
    check closeTo(kurtosis(data), -0.39613733626100345)
    # scipy.stats.skew and kurtosis give NaN for constant data.
    check isNaN(skewness(toNDArray(@[3.0, 3.0, 3.0])))
    check isNaN(kurtosis(toNDArray(@[3.0, 3.0, 3.0])))

  test "rankData":
    check rankData(data) ==
      toNDArray(@[2.0, 4.0, 6.0, 1.0, 10.0, 4.0, 7.0, 8.0, 4.0, 9.0])
    check rankData(toNDArray(@[10, 20, 20, 30])) == toNDArray(@[1.0, 2.5, 2.5, 4.0])

  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0])
    check medianAbsoluteDeviation(withHole).isNaN
    check trimmedMean(withHole, 0.0).isNaN
    check geometricMean(withHole).isNaN
    check mode(withHole).isNaN

  test "invalid input raises ValueError":
    let empty = zeros[float](0)
    expect ValueError:
      discard medianAbsoluteDeviation(empty)
    expect ValueError:
      discard geometricMean(toNDArray(@[1.0, -2.0]))
    expect ValueError:
      discard weightedMean(toNDArray(@[1.0, 2.0]), toNDArray(@[1.0]))
