## Linear regression.
##
## `linearRegression` fits a straight line to paired values, like
## `scipy.stats.linregress`. `ordinaryLeastSquares` fits several predictors
## at once and reports a t-test for each coefficient, like statsmodels' `OLS`.
##
## ```nim
## let fit = linearRegression(hours, scores)
## echo fit.slope, " ", fit.intercept, " ", fit.pValue
## ```
##
## A NaN in the input makes every result field NaN. Invalid input, such as
## too few values or a constant predictor, raises a `ValueError`.

import std/math
import num
import ./[alternative, pvalues, validation]

export Alternative

type
  LinearRegressionResult* = object
    ## Every field starts as NaN, so input with a NaN gives the default result.
    slope*: float = NaN
    intercept*: float = NaN
    rValue*: float = NaN ## the Pearson correlation coefficient
    pValue*: float = NaN ## tests whether the slope is zero
    slopeStandardError*: float = NaN
    interceptStandardError*: float = NaN

  OrdinaryLeastSquaresResult* = object
    ## The arrays have one element per coefficient. With `addIntercept` the
    ## intercept comes first, followed by one coefficient per predictor
    ## column in order.
    coefficients*: NDArray[float]
    standardErrors*: NDArray[float]
    tStatistics*: NDArray[float]
    pValues*: NDArray[float] ## two-sided, testing whether each coefficient is zero
    rSquared*: float = NaN
    adjustedRSquared*: float = NaN
    residualDegreesOfFreedom*: float = NaN

# ---------------------------------------------------------------------------
# Simple linear regression
# ---------------------------------------------------------------------------

proc linearRegression*[T: SomeNumber](
    x, y: NDArray[T], alternative = twoSided
): LinearRegressionResult =
  ## Fits the least-squares line `y = intercept + slope * x`. The p-value
  ## tests whether the slope is zero, using the t distribution with n - 2
  ## degrees of freedom; `alternative` chooses the alternative hypothesis
  ## for the slope (`less`: negative, `greater`: positive). Matches
  ## `scipy.stats.linregress`.
  ##
  ## When every `y` is equal the slope is 0 and the intercept is that value,
  ## but the correlation, p-value and standard errors are undefined and
  ## left as NaN, as scipy does. A constant `x` raises a `ValueError`.
  # Nim does not apply the field defaults to `result` by itself.
  result = LinearRegressionResult()
  requirePairedValues(x, y, 3, "linearRegression")
  if hasNaN(x) or hasNaN(y):
    return LinearRegressionResult()
  let sampleSize = float(x.size)
  let xMean = mean(x)
  let yMean = mean(y)
  let xValues = x.toSeq()
  let yValues = y.toSeq()

  # Mean squared deviations and mean cross-product of deviations.
  var xSpread = 0.0
  var ySpread = 0.0
  var crossSpread = 0.0
  for index in 0 ..< xValues.len:
    let xDeviation = float(xValues[index]) - xMean
    let yDeviation = float(yValues[index]) - yMean
    xSpread += xDeviation * xDeviation
    ySpread += yDeviation * yDeviation
    crossSpread += xDeviation * yDeviation
  xSpread /= sampleSize
  ySpread /= sampleSize
  crossSpread /= sampleSize

  if xSpread == 0.0:
    raise newException(
      ValueError, "linearRegression is undefined when all x values are equal"
    )
  result.slope = crossSpread / xSpread
  result.intercept = yMean - result.slope * xMean
  if ySpread == 0.0:
    return

  # Rounding can push a perfect correlation slightly past 1.
  let rValue = clamp(crossSpread / sqrt(xSpread * ySpread), -1.0, 1.0)
  result.rValue = rValue
  let degreesOfFreedom = sampleSize - 2.0
  # scipy adds this tiny amount so that a perfect fit gives a huge t
  # statistic, and a p-value of 0, rather than dividing by zero.
  let tiny = 1.0e-20
  let tStatistic =
    rValue * sqrt(degreesOfFreedom / ((1.0 - rValue + tiny) * (1.0 + rValue + tiny)))
  result.pValue = pValueFromT(tStatistic, degreesOfFreedom, alternative)
  result.slopeStandardError =
    sqrt((1.0 - rValue * rValue) * ySpread / xSpread / degreesOfFreedom)
  # mean(x^2) = xSpread + xMean^2
  result.interceptStandardError =
    result.slopeStandardError * sqrt(xSpread + xMean * xMean)

# ---------------------------------------------------------------------------
# Ordinary least squares
# ---------------------------------------------------------------------------

proc hasConstantColumn(design: NDArray[float]): bool =
  ## Whether any column of `design` is a non-zero constant, which acts as an
  ## intercept. statsmodels checks for this the same way.
  for column in 0 ..< design.shape[1]:
    let firstValue = design[0, column]
    if firstValue == 0.0:
      continue
    var isConstant = true
    for row in 1 ..< design.shape[0]:
      if design[row, column] != firstValue:
        isConstant = false
        break
    if isConstant:
      return true
  return false

proc ordinaryLeastSquares*[T, U: SomeNumber](
    predictors: NDArray[T], response: NDArray[U], addIntercept = true
): OrdinaryLeastSquaresResult =
  ## Fits `response = intercept + predictors * coefficients` by least
  ## squares, with one predictor per column of the n x k array `predictors`
  ## (a 1-d array is taken as a single predictor). Each coefficient gets a
  ## standard error, a t statistic and a two-sided p-value from the t
  ## distribution with n - p residual degrees of freedom, where p is the
  ## number of coefficients.
  ##
  ## Matches `statsmodels.api.OLS(response, design).fit()`, where `design`
  ## is `sm.add_constant(predictors)` when `addIntercept` is true. As in
  ## statsmodels, R-squared is measured around the mean of `response` when
  ## the model has an intercept (added, or a constant predictor column) and
  ## around zero otherwise.
  ##
  ## Raises a `ValueError` if there are not more observations than
  ## coefficients, or if the predictors are linearly dependent.
  # Nim does not apply the field defaults to `result` by itself.
  result = OrdinaryLeastSquaresResult()
  if predictors.ndim notin [1, 2]:
    raise
      newException(ValueError, "ordinaryLeastSquares requires 1-d or 2-d predictors")
  if response.ndim != 1:
    raise newException(ValueError, "ordinaryLeastSquares requires a 1-d response")
  var predictorMatrix = predictors.astype(float)
  if predictorMatrix.ndim == 1:
    predictorMatrix = predictorMatrix.reshape(predictorMatrix.size, 1)
  let observationCount = predictorMatrix.shape[0]
  if response.size != observationCount:
    raise newException(
      ValueError,
      "ordinaryLeastSquares requires one response value per row of predictors",
    )

  var design = predictorMatrix
  if addIntercept:
    design = concat([ones[float](observationCount, 1), predictorMatrix], axis = 1)
  let coefficientCount = design.shape[1]
  if observationCount <= coefficientCount:
    raise newException(
      ValueError, "ordinaryLeastSquares requires more observations than coefficients"
    )

  let responseValues = response.astype(float)
  if hasNaN(design) or hasNaN(responseValues):
    let allNaN = full([coefficientCount], NaN)
    result.coefficients = allNaN
    result.standardErrors = allNaN
    result.tStatistics = allNaN
    result.pValues = allNaN
    return

  if matrixRank(design) < coefficientCount:
    raise newException(
      ValueError, "ordinaryLeastSquares requires linearly independent predictor columns"
    )

  let coefficients = lstsq(design, responseValues)
  let residuals = responseValues - matmul(design, coefficients)
  let residualSumOfSquares = sum(residuals * residuals)
  let residualDegreesOfFreedom = float(observationCount - coefficientCount)
  let residualVariance = residualSumOfSquares / residualDegreesOfFreedom

  # Var(coefficients) = residual variance * inverse(X'X). With X = QR,
  # inverse(X'X) = inverse(R) inverse(R)', whose diagonal is the row sums of
  # squares of inverse(R); this avoids forming X'X, which squares the
  # condition number.
  let rInverse = inv(qr(design).r)
  let coefficientVariances = sum(rInverse * rInverse, axis = 1) * residualVariance
  let standardErrors = sqrt(coefficientVariances)
  let tStatistics = coefficients / standardErrors
  var pValues = newSeq[float](coefficientCount)
  for index in 0 ..< coefficientCount:
    pValues[index] = pValueFromT(tStatistics[index], residualDegreesOfFreedom, twoSided)

  let hasIntercept = addIntercept or hasConstantColumn(predictorMatrix)
  var totalSumOfSquares: float
  var interceptCount: float
  if hasIntercept:
    let centeredResponse = responseValues - mean(responseValues)
    totalSumOfSquares = sum(centeredResponse * centeredResponse)
    interceptCount = 1.0
  else:
    totalSumOfSquares = sum(responseValues * responseValues)
    interceptCount = 0.0

  result.coefficients = coefficients
  result.standardErrors = standardErrors
  result.tStatistics = tStatistics
  result.pValues = toNDArray(pValues)
  result.residualDegreesOfFreedom = residualDegreesOfFreedom
  result.rSquared = 1.0 - residualSumOfSquares / totalSumOfSquares
  result.adjustedRSquared =
    1.0 -
    (float(observationCount) - interceptCount) / residualDegreesOfFreedom *
    (1.0 - result.rSquared)
