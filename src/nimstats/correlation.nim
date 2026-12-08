## Rank correlation between two arrays of paired values.
##
## For covariance and Pearson correlation use `num`'s `cov` and `corr`.
##
## Both arrays must have the same size and at least two values. A NaN in
## either array makes the result NaN. Invalid input raises a `ValueError`.

import std/math
import num
import ./[descriptive, validation]

proc spearmanCorrelation*[T: SomeNumber](x, y: NDArray[T]): float =
  ## Returns the Spearman rank correlation coefficient: the Pearson
  ## correlation of the ranks of `x` and `y`. Measures how well the
  ## relationship can be described by any monotonic function.
  requirePairedValues(x, y, 2, "spearmanCorrelation")
  # rankData turns NaN input into NaN ranks, so NaN propagates through corr.
  # Rounding can push corr slightly past 1, so clamp to the valid range.
  result = clamp(corr(rankData(x), rankData(y)), -1.0, 1.0)

proc kendallTau*[T: SomeNumber](x, y: NDArray[T]): float =
  ## Returns Kendall's tau-b rank correlation coefficient, which accounts for
  ## ties. Compares every pair of observations, so takes O(n^2) time.
  requirePairedValues(x, y, 2, "kendallTau")
  if hasNaN(x) or hasNaN(y):
    return NaN
  let xValues = x.toSeq()
  let yValues = y.toSeq()
  var concordantPairs = 0
  var discordantPairs = 0
  var pairsTiedOnlyInX = 0
  var pairsTiedOnlyInY = 0
  for first in 0 ..< xValues.len:
    for second in first + 1 ..< xValues.len:
      let differenceX = float(xValues[first]) - float(xValues[second])
      let differenceY = float(yValues[first]) - float(yValues[second])
      if differenceX == 0.0 and differenceY == 0.0:
        continue
      elif differenceX == 0.0:
        pairsTiedOnlyInX += 1
      elif differenceY == 0.0:
        pairsTiedOnlyInY += 1
      elif differenceX * differenceY > 0.0:
        concordantPairs += 1
      else:
        discordantPairs += 1
  let untiedPairs = concordantPairs + discordantPairs
  let denominator =
    sqrt(float(untiedPairs + pairsTiedOnlyInX) * float(untiedPairs + pairsTiedOnlyInY))
  if denominator == 0.0:
    raise newException(ValueError, "kendallTau is undefined when x or y is constant")
  result = float(concordantPairs - discordantPairs) / denominator
