## Expected values were computed with scipy.stats (scipy 1.18): the
## `confidence_interval()` of ttest_1samp, ttest_ind (equal_var=False for
## Welch, True for Student), ttest_rel and pearsonr.

import std/[math, unittest]
import num
import nimstats

let
  a = toNDArray(@[5.1, 4.9, 6.2, 5.8, 6.0, 5.5, 5.3, 6.1])
  b = toNDArray(@[4.8, 5.0, 4.6, 5.2, 4.9, 5.4, 4.7, 5.0, 5.3, 4.4])
  before = toNDArray(@[72.0, 75.5, 68.2, 80.1, 77.3, 70.0, 74.8])
  after = toNDArray(@[70.1, 74.0, 68.5, 77.2, 75.0, 69.1, 73.0])
  x = toNDArray(@[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  y = toNDArray(@[5.0, 3.1, 4.4, 2.0, 6.3, 1.2, 3.3, 2.9])

proc closeTo(actual, expected: float, tolerance = 1e-10): bool =
  if actual == expected:
    # Also covers matching infinite bounds.
    return true
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

proc matches(interval: ConfidenceInterval, lower, upper: float): bool =
  closeTo(interval.lower, lower) and closeTo(interval.upper, upper)

suite "meanConfidenceInterval":
  test "two-sided":
    check matches(meanConfidenceInterval(a), 5.206762143815647, 6.018237856184353)
    check matches(
      meanConfidenceInterval(a, confidenceLevel = 0.90),
      5.287415682234007,
      5.937584317765992,
    )

  test "one-sided":
    check matches(
      meanConfidenceInterval(a, alternative = less), -Inf, 5.937584317765992
    )
    check matches(
      meanConfidenceInterval(a, alternative = greater), 5.287415682234007, Inf
    )
    check matches(
      meanConfidenceInterval(a, confidenceLevel = 0.90, alternative = less),
      -Inf,
      5.855281998316292,
    )
    check matches(
      meanConfidenceInterval(a, confidenceLevel = 0.90, alternative = greater),
      5.369718001683708,
      Inf,
    )

  test "integer input":
    let interval = meanConfidenceInterval(toNDArray(@[1, 2, 3, 4, 5]))
    check closeTo((interval.lower + interval.upper) / 2.0, 3.0)

suite "meanDifferenceConfidenceInterval":
  test "Welch (default)":
    check matches(
      meanDifferenceConfidenceInterval(a, b), 0.24777367801768557, 1.1172263219823146
    )
    check matches(
      meanDifferenceConfidenceInterval(a, b, confidenceLevel = 0.90),
      0.3272886784386641,
      1.037711321561336,
    )
    check matches(
      meanDifferenceConfidenceInterval(a, b, alternative = less),
      -Inf,
      1.037711321561336,
    )
    check matches(
      meanDifferenceConfidenceInterval(a, b, alternative = greater),
      0.32728867843866427,
      Inf,
    )

  test "Student (equal variances)":
    check matches(
      meanDifferenceConfidenceInterval(a, b, equalVariance = true),
      0.28108229056671047,
      1.0839177094332897,
    )
    check matches(
      meanDifferenceConfidenceInterval(a, b, equalVariance = true, alternative = less),
      -Inf,
      1.0130943083991686,
    )
    check matches(
      meanDifferenceConfidenceInterval(
        a, b, equalVariance = true, alternative = greater
      ),
      0.35190569160083157,
      Inf,
    )

suite "pairedMeanDifferenceConfidenceInterval":
  test "two- and one-sided":
    check matches(
      pairedMeanDifferenceConfidenceInterval(before, after),
      0.6151865387525199,
      2.527670604104623,
    )
    check matches(
      pairedMeanDifferenceConfidenceInterval(before, after, alternative = less),
      -Inf,
      2.3308145952554997,
    )
    check matches(
      pairedMeanDifferenceConfidenceInterval(before, after, alternative = greater),
      0.812042547601643,
      Inf,
    )

suite "pearsonConfidenceInterval":
  test "two-sided":
    check matches(
      pearsonConfidenceInterval(x, y), -0.841556201170165, 0.48274862810594105
    )
    check matches(
      pearsonConfidenceInterval(x, y, confidenceLevel = 0.99),
      -0.9054921763126879,
      0.6651451841372741,
    )

  test "one-sided":
    check matches(
      pearsonConfidenceInterval(x, y, alternative = less), -1.0, 0.367595689544965
    )
    check matches(
      pearsonConfidenceInterval(x, y, confidenceLevel = 0.99, alternative = less),
      -1.0,
      0.5982477573627013,
    )
    check matches(
      pearsonConfidenceInterval(x, y, alternative = greater), -0.7952524240649974, 1.0
    )
    check matches(
      pearsonConfidenceInterval(x, y, confidenceLevel = 0.99, alternative = greater),
      -0.8832445722603174,
      1.0,
    )

suite "edge cases":
  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    check meanConfidenceInterval(withHole).lower.isNaN
    check meanDifferenceConfidenceInterval(withHole, b).upper.isNaN
    check pairedMeanDifferenceConfidenceInterval(withHole, x).lower.isNaN
    check pearsonConfidenceInterval(withHole, y).upper.isNaN

  test "invalid input":
    expect ValueError:
      discard meanConfidenceInterval(toNDArray(@[1.0]))
    expect ValueError:
      discard meanConfidenceInterval(a, confidenceLevel = 1.0)
    expect ValueError:
      discard meanConfidenceInterval(a, confidenceLevel = 0.0)
    expect ValueError:
      discard meanDifferenceConfidenceInterval(a, toNDArray(@[1.0]))
    expect ValueError:
      discard meanDifferenceConfidenceInterval(full([3], 1.0), full([4], 2.0))
    expect ValueError:
      discard pairedMeanDifferenceConfidenceInterval(before, a)
    expect ValueError:
      discard pearsonConfidenceInterval(x, a[0 ..< 5])
    let constantInterval = pearsonConfidenceInterval(x, full([8], 1.0))
    check constantInterval.lower.isNaN and constantInterval.upper.isNaN
