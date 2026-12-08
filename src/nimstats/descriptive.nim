## Descriptive statistics built on `num` arrays.
##
## `num` already provides `mean`, `variance`, `std`, `median`, `quantile`,
## `percentile`, `iqr`, `zscore`, `cov` and `corr`; this module adds what it
## does not have. Every proc works on the whole array, whatever its shape.
##
## NaN handling follows `num`: a NaN anywhere in the input makes the result
## NaN. An empty array or other invalid input raises a `ValueError`.

import std/math
import num
import ./[arrayutils, validation]

proc medianAbsoluteDeviation*[T: SomeNumber](values: NDArray[T]): float =
  ## Returns the median of the absolute deviations from the median.
  ##
  ## Multiply the result by 1.4826 to get a robust estimate of the standard
  ## deviation for normally distributed data.
  requireAtLeast(values, 1, "medianAbsoluteDeviation")
  let center = median(values)
  let deviations = values.mapIt(abs(float(it) - center))
  result = median(deviations)

proc multimode*[T: SomeNumber](values: NDArray[T]): NDArray[T] =
  ## Returns all of the most common values, sorted in ascending order.
  requireAtLeast(values, 1, "multimode")
  when T is SomeFloat:
    if hasNaN(values):
      return toNDArray([T(NaN)])
  # uniqueCounts returns the distinct values in ascending order.
  let (distinctValues, counts) = uniqueCounts(values)
  let highestCount = max(counts)
  var mostCommon: seq[T]
  for index, count in counts.toSeq():
    if count == highestCount:
      mostCommon.add(distinctValues[index])
  result = toNDArray(mostCommon)

proc mode*[T: SomeNumber](values: NDArray[T]): T =
  ## Returns the most common value. If several values are equally common,
  ## the smallest of them is returned. See `multimode` to get all of them.
  result = multimode(values).toSeq()[0]

proc weightedMean*[T: SomeNumber](values: NDArray[T], weights: NDArray[float]): float =
  ## Returns the mean of `values`, with each value weighted by the matching
  ## entry in `weights`. Weights must not be negative.
  requireAtLeast(values, 1, "weightedMean")
  if values.shape != weights.shape:
    raise newException(ValueError, "values and weights must have the same shape")
  if min(weights) < 0.0:
    raise newException(ValueError, "weights must not be negative")
  let totalWeight = sum(weights)
  if totalWeight == 0.0:
    raise newException(ValueError, "weights must not all be zero")
  result = sum(values.astype(float) * weights) / totalWeight

proc geometricMean*[T: SomeNumber](values: NDArray[T]): float =
  ## Returns the n-th root of the product of `values`. All values must be
  ## positive.
  requireAtLeast(values, 1, "geometricMean")
  if float(min(values)) <= 0.0:
    raise newException(ValueError, "geometricMean requires positive values")
  result = exp(mean(ln(values)))

proc harmonicMean*[T: SomeNumber](values: NDArray[T]): float =
  ## Returns the reciprocal of the mean of the reciprocals of `values`. All
  ## values must be positive.
  requireAtLeast(values, 1, "harmonicMean")
  if float(min(values)) <= 0.0:
    raise newException(ValueError, "harmonicMean requires positive values")
  result = float(values.size) / sum(reciprocal(values))

proc trimmedMean*[T: SomeNumber](values: NDArray[T], proportionToCut: float): float =
  ## Returns the mean after removing `proportionToCut` of the values from
  ## each end of the sorted data. For example 0.1 removes the lowest 10% and
  ## the highest 10%. The number removed from each end is rounded down.
  requireAtLeast(values, 1, "trimmedMean")
  if proportionToCut.isNaN or proportionToCut < 0.0 or proportionToCut >= 0.5:
    raise
      newException(ValueError, "proportionToCut must be at least 0 and less than 0.5")
  if hasNaN(values):
    return NaN
  let sortedValues = sortedArray(values)
  let numberToCut = int(floor(proportionToCut * float(values.size)))
  let keptValues = sortedValues[numberToCut ..< values.size - numberToCut]
  result = mean(keptValues)

proc centralMoment[T: SomeNumber](values: NDArray[T], order: int): float =
  ## Returns the mean of (value - mean) ^ order.
  let center = mean(values)
  result = mean(values.mapIt((float(it) - center) ^ order))

proc skewness*[T: SomeNumber](values: NDArray[T]): float =
  ## Returns the sample skewness: the third central moment divided by the
  ## second central moment to the power 1.5. Matches `scipy.stats.skew`.
  requireAtLeast(values, 1, "skewness")
  let secondMoment = variance(values)
  if secondMoment == 0.0:
    raise newException(ValueError, "skewness is undefined when all values are equal")
  result = centralMoment(values, 3) / pow(secondMoment, 1.5)

proc kurtosis*[T: SomeNumber](values: NDArray[T]): float =
  ## Returns the excess kurtosis: the fourth central moment divided by the
  ## squared second central moment, minus 3 so that a normal distribution
  ## scores 0. Matches `scipy.stats.kurtosis`.
  requireAtLeast(values, 1, "kurtosis")
  let secondMoment = variance(values)
  if secondMoment == 0.0:
    raise newException(ValueError, "kurtosis is undefined when all values are equal")
  result = centralMoment(values, 4) / (secondMoment * secondMoment) - 3.0

proc rankData*[T: SomeNumber](values: NDArray[T]): NDArray[float] =
  ## Returns the rank of each value as a 1-d array, starting from 1 for the
  ## smallest value. Tied values all receive the average of the ranks they
  ## cover, so the ranks of `[10, 20, 20, 30]` are `[1, 2.5, 2.5, 4]`.
  ## Multi-dimensional input is ranked in flattened order.
  if hasNaN(values):
    return full([values.size], NaN)
  let valueList = values.toSeq()
  let sortOrder = argsort(values).toSeq()
  var ranks = newSeq[float](valueList.len)
  var groupStart = 0
  while groupStart < sortOrder.len:
    # Find the last position holding the same value as groupStart.
    let groupValue = valueList[sortOrder[groupStart]]
    var groupEnd = groupStart
    while groupEnd + 1 < sortOrder.len and
        valueList[sortOrder[groupEnd + 1]] == groupValue:
      groupEnd += 1
    let averageRank = float(groupStart + groupEnd) / 2.0 + 1.0
    for position in groupStart .. groupEnd:
      ranks[sortOrder[position]] = averageRank
    groupStart = groupEnd + 1
  result = toNDArray(ranks)

# ---------------------------------------------------------------------------
# Along one axis
# ---------------------------------------------------------------------------
#
# Each returns the statistic of every 1-d lane along `axis`, in an array
# with that axis removed. For example `skewness(table, axis = 0)` gives the
# skewness of each column of a 2-d table.

proc medianAbsoluteDeviation*[T: SomeNumber](
    values: NDArray[T], axis: int
): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    medianAbsoluteDeviation(lane)
  result = reduceAlongAxis(values, axis, statistic)

proc geometricMean*[T: SomeNumber](values: NDArray[T], axis: int): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    geometricMean(lane)
  result = reduceAlongAxis(values, axis, statistic)

proc harmonicMean*[T: SomeNumber](values: NDArray[T], axis: int): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    harmonicMean(lane)
  result = reduceAlongAxis(values, axis, statistic)

proc trimmedMean*[T: SomeNumber](
    values: NDArray[T], proportionToCut: float, axis: int
): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    trimmedMean(lane, proportionToCut)
  result = reduceAlongAxis(values, axis, statistic)

proc skewness*[T: SomeNumber](values: NDArray[T], axis: int): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    skewness(lane)
  result = reduceAlongAxis(values, axis, statistic)

proc kurtosis*[T: SomeNumber](values: NDArray[T], axis: int): NDArray[float] =
  let statistic = proc(lane: NDArray[float]): float =
    kurtosis(lane)
  result = reduceAlongAxis(values, axis, statistic)
