## Expected values were computed with scipy.stats.

import std/[math, unittest]
import num
import nimstats

proc allClose(actual: NDArray[float], expected: seq[float]): bool =
  result = actual.size == expected.len
  for index, value in actual.toSeq():
    result = result and abs(value - expected[index]) <= 1e-12 * max(1.0, abs(value))

let table =
  toNDArray(@[2.0, 3.5, 1.0, 8.0, 4.0, 1.5, 2.0, 9.5, 7.0, 2.5, 3.0, 4.0]).reshape(3, 4)

suite "missing values":
  test "dropNaN keeps the other values in order":
    let cleaned = dropNaN(toNDArray(@[1.0, NaN, 3.0, NaN, 2.0]))
    check cleaned.toSeq() == @[1.0, 3.0, 2.0]
    check dropNaN(full([3], NaN)).size == 0

  test "dropNaNPairs drops a pair when either value is NaN":
    let (cleanX, cleanY) =
      dropNaNPairs(toNDArray(@[1.0, NaN, 3.0, 4.0]), toNDArray(@[5.0, 6.0, NaN, 8.0]))
    check cleanX.toSeq() == @[1.0, 4.0]
    check cleanY.toSeq() == @[5.0, 8.0]
    expect ValueError:
      discard dropNaNPairs(toNDArray(@[1.0]), toNDArray(@[1.0, 2.0]))

suite "statistics along an axis":
  test "match scipy along each axis of a 2-d table":
    check allClose(
      skewness(table, axis = 0), @[0.23906314692954522, 0.0, 0.0, -0.4922084283307177]
    )
    check allClose(
      kurtosis(table, axis = 1),
      @[-0.9546470730630667, -0.9197947610045909, -0.9292307692307693],
    )
    check allClose(
      geometricMean(table, axis = 0),
      @[3.8258623655447774, 2.358846990158267, 1.8171205928321397, 6.723950813597927],
    )
    check allClose(
      harmonicMean(table, axis = 1),
      @[2.093457943925234, 2.6282420749279543, 3.551797040169133],
    )
    check allClose(medianAbsoluteDeviation(table, axis = 0), @[2.0, 1.0, 1.0, 1.5])

  test "3-d arrays and negative axes":
    let cube = pow(arange(24).astype(float).reshape(2, 3, 4), 1.5)
    let skewOfMiddleAxis = skewness(cube, axis = 1)
    check skewOfMiddleAxis.shape == @[2, 4]
    check allClose(
      skewOfMiddleAxis,
      @[
        0.3405873822326918, 0.2581586606133115, 0.21110761059666053, 0.1791621360433069,
        0.07686817130970895, 0.07231136437251877, 0.06826635929927641,
        0.0646512538699016,
      ],
    )
    check allClose(
      trimmedMean(cube, 0.25, axis = -1),
      @[
        1.9142135623730951, 12.938639172099009, 29.311388300841898, 49.62768499793352,
        73.23016400182368, 99.71161815509404,
      ],
    )

  test "reduceAlongAxis accepts any statistic":
    let columnRanges = reduceAlongAxis(
      table,
      0,
      proc(lane: NDArray[float]): float =
        max(lane) - min(lane),
    )
    check columnRanges.toSeq() == @[5.0, 2.0, 2.0, 5.5]
    expect ValueError:
      discard skewness(table, axis = 2)
