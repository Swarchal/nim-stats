## Helpers for preparing arrays: removing missing values, and applying a
## statistic along one axis of a multi-dimensional array.
##
## Missing values: every nimstats proc propagates NaN, like scipy's
## `nan_policy="propagate"`. To ignore missing values instead (scipy's
## `nan_policy="omit"`), remove them first:
##
## ```nim
## echo skewness(dropNaN(values))
## let (cleanX, cleanY) = dropNaNPairs(x, y)
## echo kendallTauTest(cleanX, cleanY).pValue
## ```
##
## Axes: the descriptive statistics have `axis` overloads, and
## `reduceAlongAxis` applies any other statistic the same way:
##
## ```nim
## let table = randn(100, 3)
## echo skewness(table, axis = 0)  # the skewness of each column
## ```

import num

proc dropNaN*[T: SomeFloat](values: NDArray[T]): NDArray[T] =
  ## Returns the values that are not NaN, as a 1-d array in their original
  ## (flattened) order.
  var keptValues: seq[T]
  for value in values:
    if value == value: # false only for NaN
      keptValues.add(value)
  result = toNDArray(keptValues)

proc dropNaNPairs*[T: SomeFloat](x, y: NDArray[T]): tuple[x, y: NDArray[T]] =
  ## Returns `x` and `y` without the pairs where either value is NaN, as 1-d
  ## arrays. For paired tests and correlations, where dropping values from
  ## one array alone would misalign the pairs.
  if x.size != y.size:
    raise newException(ValueError, "dropNaNPairs requires x and y of the same size")
  let xValues = x.toSeq()
  let yValues = y.toSeq()
  var keptX, keptY: seq[T]
  for index in 0 ..< xValues.len:
    if xValues[index] == xValues[index] and yValues[index] == yValues[index]:
      keptX.add(xValues[index])
      keptY.add(yValues[index])
  result = (toNDArray(keptX), toNDArray(keptY))

proc reduceAlongAxis*[T: SomeNumber](
    values: NDArray[T], axis: int, statistic: proc(lane: NDArray[float]): float
): NDArray[float] =
  ## Applies `statistic` to each 1-d lane of `values` along `axis`, like
  ## numpy's `apply_along_axis` for a statistic returning one number. The
  ## result has the shape of `values` with `axis` removed; a 1-d input gives
  ## a single-element array. A negative `axis` counts from the end.
  let dimensionCount = values.ndim
  let normalisedAxis = (if axis < 0: axis + dimensionCount else: axis)
  if normalisedAxis < 0 or normalisedAxis >= dimensionCount:
    raise newException(
      ValueError,
      "axis " & $axis & " is out of range for an array with " & $dimensionCount &
        " dimensions",
    )
  # Move the axis to the end, so each lane is a run of consecutive values.
  var axisOrder: seq[int]
  var resultShape: seq[int]
  for dimension in 0 ..< dimensionCount:
    if dimension != normalisedAxis:
      axisOrder.add(dimension)
      resultShape.add(values.shape[dimension])
  axisOrder.add(normalisedAxis)
  if resultShape.len == 0:
    resultShape.add(1)
  let laneLength = values.shape[normalisedAxis]
  if laneLength == 0:
    raise newException(ValueError, "cannot reduce along an axis of length 0")
  let orderedValues = values.astype(float).transpose(axisOrder).toSeq()
  let laneCount = orderedValues.len div laneLength
  var reducedValues = newSeq[float](laneCount)
  for laneIndex in 0 ..< laneCount:
    let laneStart = laneIndex * laneLength
    reducedValues[laneIndex] =
      statistic(toNDArray(orderedValues[laneStart ..< laneStart + laneLength]))
  result = toNDArray(reducedValues).reshape(resultShape)
