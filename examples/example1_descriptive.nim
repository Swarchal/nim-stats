## Summarising a dataset: the basics come from num, the rest from nimstats.
##
## Run with: nim r examples/example1_descriptive.nim

import std/strformat
import num, nimstats

# Reaction times in milliseconds, one of them missing (NaN).
let reactionTimes = toNDArray(
  @[312.0, 298.0, 335.0, 401.0, 287.0, 310.0, NaN, 296.0, 512.0, 305.0, 322.0, 299.0]
)

# Most statistics propagate NaN, like numpy. Drop missing values first to
# ignore them, as scipy's nan_policy="omit" does.
echo &"mean with the missing value: {mean(reactionTimes)}"
let observed = dropNaN(reactionTimes)
echo &"values kept: {observed.size} of {reactionTimes.size}"

echo "\nCentre"
echo &"  mean            {mean(observed):8.2f}"
echo &"  median          {median(observed):8.2f}"
echo &"  10% trimmed     {trimmedMean(observed, 0.1):8.2f}"
echo &"  geometric mean  {geometricMean(observed):8.2f}"
echo &"  harmonic mean   {harmonicMean(observed):8.2f}"

echo "\nSpread"
echo &"  std (ddof = 1)  {std(observed, ddof = 1):8.2f}"
echo &"  IQR             {iqr(observed):8.2f}"
echo &"  MAD             {medianAbsoluteDeviation(observed):8.2f}"

echo "\nShape: a long right tail gives positive skewness"
echo &"  skewness        {skewness(observed):8.3f}"
echo &"  excess kurtosis {kurtosis(observed):8.3f}"

# Ranks, with ties sharing the average rank.
let scores = toNDArray(@[7, 9, 9, 4, 7, 10])
echo &"\nmode of {scores.toSeq()}: {mode(scores)}"
echo &"ranks: {rankData(scores).toSeq()}"

# Statistics along an axis: one value per column of a table.
# Rows are plants, columns are height, leaf count and leaf width.
let plants = toNDArray(
    @[12.1, 8.0, 2.2, 14.3, 9.0, 2.6, 11.8, 7.0, 2.1, 19.5, 12.0, 3.4, 13.0, 8.0, 2.4]
  )
  .reshape(5, 3)
echo &"\nskewness of each column: {skewness(plants, axis = 0).toSeq()}"
echo &"geometric mean of each column: {geometricMean(plants, axis = 0).toSeq()}"
