## Pair counts behind Kendall's tau, shared by `kendallTau` and
## `kendallTauTest`. Used internally; not re-exported from `nimstats`.
##
## Counting concordant and discordant pairs directly compares every pair,
## which takes O(n^2) time. Instead the pairs are sorted by x (then y), and
## the discordant pairs are the inversions left in the y values, which a
## merge sort counts in O(n log n) time (Knight's algorithm).

import std/algorithm
import num

type KendallPairCounts* = object
  sampleSize*: int
  totalPairs*: int ## n(n-1)/2
  discordantPairs*: int ## pairs ordered one way by x and the other by y
  pairsTiedInX*: int ## includes pairs tied in both
  pairsTiedInY*: int ## includes pairs tied in both
  pairsTiedInBoth*: int
  ## Sums over groups of t tied values, used by the variance of tau:
  xTieCubicTerm*: float ## sum of t(t-1)(t-2) over x ties
  xTieVarianceTerm*: float ## sum of t(t-1)(2t+5) over x ties
  yTieCubicTerm*: float
  yTieVarianceTerm*: float

proc pairsWithin(groupSize: int): int =
  result = groupSize * (groupSize - 1) div 2

proc addTieGroups[T](
    values: NDArray[T], tiedPairs: var int, cubicTerm, varianceTerm: var float
) =
  ## Adds the tie terms for each group of equal values.
  for groupSize in uniqueCounts(values).counts:
    let size = float(groupSize)
    tiedPairs += pairsWithin(groupSize)
    cubicTerm += size * (size - 1.0) * (size - 2.0)
    varianceTerm += size * (size - 1.0) * (2.0 * size + 5.0)

proc countInversions(
    values: var seq[float], buffer: var seq[float], low, high: int
): int =
  ## Sorts values[low ..< high] and returns how many pairs in it were in
  ## strictly decreasing order. Equal values do not count as inverted.
  if high - low < 2:
    return 0
  let middle = (low + high) div 2
  result = countInversions(values, buffer, low, middle)
  result += countInversions(values, buffer, middle, high)
  var leftIndex = low
  var rightIndex = middle
  var outputIndex = low
  while leftIndex < middle and rightIndex < high:
    if values[rightIndex] < values[leftIndex]:
      # Every value still waiting on the left is larger than this one.
      result += middle - leftIndex
      buffer[outputIndex] = values[rightIndex]
      rightIndex += 1
    else:
      buffer[outputIndex] = values[leftIndex]
      leftIndex += 1
    outputIndex += 1
  while leftIndex < middle:
    buffer[outputIndex] = values[leftIndex]
    leftIndex += 1
    outputIndex += 1
  while rightIndex < high:
    buffer[outputIndex] = values[rightIndex]
    rightIndex += 1
    outputIndex += 1
  for index in low ..< high:
    values[index] = buffer[index]

proc countKendallPairs*[T: SomeNumber](x, y: NDArray[T]): KendallPairCounts =
  ## Counts the pairs Kendall's tau needs. `x` and `y` must have the same
  ## size and contain no NaN.
  let xValues = x.toSeq()
  let yValues = y.toSeq()
  var pairs: seq[tuple[xValue, yValue: float]]
  for index in 0 ..< xValues.len:
    pairs.add((float(xValues[index]), float(yValues[index])))
  pairs.sort()
  result.sampleSize = pairs.len
  result.totalPairs = pairsWithin(pairs.len)

  addTieGroups(x, result.pairsTiedInX, result.xTieCubicTerm, result.xTieVarianceTerm)
  addTieGroups(y, result.pairsTiedInY, result.yTieCubicTerm, result.yTieVarianceTerm)

  # Pairs tied in both are runs of equal pairs once sorted.
  var groupStart = 0
  for index in 1 .. pairs.len:
    if index == pairs.len or pairs[index] != pairs[index - 1]:
      result.pairsTiedInBoth += pairsWithin(index - groupStart)
      groupStart = index

  # Pairs sorted by x, then y, are discordant exactly where their y values
  # are inverted. Pairs tied in x are sorted by y, so never count.
  var sortedYValues = newSeq[float](pairs.len)
  for index, pair in pairs:
    sortedYValues[index] = pair.yValue
  var buffer = newSeq[float](pairs.len)
  result.discordantPairs = countInversions(sortedYValues, buffer, 0, sortedYValues.len)

proc concordantMinusDiscordant*(counts: KendallPairCounts): int =
  ## Concordant minus discordant pairs, ignoring pairs tied in x or y.
  result =
    counts.totalPairs - counts.pairsTiedInX - counts.pairsTiedInY +
    counts.pairsTiedInBoth - 2 * counts.discordantPairs
