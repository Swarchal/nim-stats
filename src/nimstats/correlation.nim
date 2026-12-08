## Rank correlation between two arrays of paired values.
##
## For covariance and Pearson correlation use `num`'s `cov` and `corr`.
##
## Both arrays must have the same size and at least two values. A NaN in
## either array, or a constant array, makes the result NaN, as with `num`'s
## `corr`. Invalid input raises a `ValueError`.

import std/math
import num
import ./[descriptive, kendallcounts, validation]

proc spearmanCorrelation*[T: SomeNumber](x, y: NDArray[T]): float =
  ## Returns the Spearman rank correlation coefficient: the Pearson
  ## correlation of the ranks of `x` and `y`. Measures how well the
  ## relationship can be described by any monotonic function.
  requirePairedValues(x, y, 2, "spearmanCorrelation")
  # rankData turns NaN input into NaN ranks, so NaN propagates through corr.
  result = corr(rankData(x), rankData(y))

proc kendallTau*[T: SomeNumber](x, y: NDArray[T]): float =
  ## Returns Kendall's tau-b rank correlation coefficient, which accounts for
  ## ties. Takes O(n log n) time. Matches `scipy.stats.kendalltau`.
  requirePairedValues(x, y, 2, "kendallTau")
  if hasNaN(x) or hasNaN(y):
    return NaN
  let counts = countKendallPairs(x, y)
  if counts.pairsTiedInX == counts.totalPairs or counts.pairsTiedInY == counts.totalPairs:
    return NaN
  let denominator =
    sqrt(float(counts.totalPairs - counts.pairsTiedInX)) *
    sqrt(float(counts.totalPairs - counts.pairsTiedInY))
  result = clamp(float(concordantMinusDiscordant(counts)) / denominator, -1.0, 1.0)
