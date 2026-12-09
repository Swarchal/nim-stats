## Linear and generalized linear regression.
##
## `linearRegression` fits a straight line to paired values, like
## `scipy.stats.linregress`. `ordinaryLeastSquares` fits several predictors
## at once and reports a t-test for each coefficient, like statsmodels' `OLS`.
## `logisticRegression` (0/1 responses) and `poissonRegression` (counts) are
## generalized linear models, like statsmodels' `GLM` with the binomial and
## Poisson families.
##
## ```nim
## let fit = linearRegression(hours, scores)
## echo fit.slope, " ", fit.intercept, " ", fit.pValue
## ```
##
## A NaN in the input makes every result field NaN. Invalid input, such as
## too few values or a constant predictor, raises a `ValueError`.

import std/[fenv, math]
import num
import ./[alternative, distributions, pvalues, validation]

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
    hasAddedIntercept: bool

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

proc designFromPredictors[T: SomeNumber](
    predictors: NDArray[T], addIntercept: bool, procName: string
): NDArray[float] =
  ## The n x p design matrix: the predictors as float columns (a 1-d array
  ## is one column), after a column of ones when `addIntercept` is true.
  if predictors.ndim notin [1, 2]:
    raise newException(ValueError, procName & " requires 1-d or 2-d predictors")
  var predictorMatrix = predictors.astype(float)
  if predictorMatrix.ndim == 1:
    predictorMatrix = predictorMatrix.reshape(predictorMatrix.size, 1)
  result = predictorMatrix
  if addIntercept:
    let observationCount = predictorMatrix.shape[0]
    result = concat([ones[float](observationCount, 1), predictorMatrix], axis = 1)

proc buildDesignMatrix[T, U: SomeNumber](
    predictors: NDArray[T], response: NDArray[U], addIntercept: bool, procName: string
): NDArray[float] =
  ## The design matrix for fitting, as `designFromPredictors`. Also checks
  ## the response's shape, and that there are more observations than
  ## coefficients.
  if response.ndim != 1:
    raise newException(ValueError, procName & " requires a 1-d response")
  result = designFromPredictors(predictors, addIntercept, procName)
  let observationCount = result.shape[0]
  if response.size != observationCount:
    raise newException(
      ValueError, procName & " requires one response value per row of predictors"
    )
  if observationCount <= result.shape[1]:
    raise newException(
      ValueError, procName & " requires more observations than coefficients"
    )

proc predictionDesign[T: SomeNumber](
    predictors: NDArray[T], coefficients: NDArray[float], hasAddedIntercept: bool
): NDArray[float] =
  ## The design matrix for predicting from a fit with these coefficients,
  ## checking that `predictors` has as many columns as the fit had.
  if coefficients.size == 0:
    raise newException(ValueError, "predict requires a fitted model")
  result = designFromPredictors(predictors, hasAddedIntercept, "predict")
  if result.shape[1] != coefficients.size:
    let predictorCount =
      if hasAddedIntercept:
        coefficients.size - 1
      else:
        coefficients.size
    raise newException(
      ValueError,
      "predict requires " & $predictorCount & " predictor columns, as in the fit",
    )

proc requireFullColumnRank(design: NDArray[float], procName: string) =
  ## Raises a `ValueError` if some column of `design` is a linear combination
  ## of the others, which leaves the coefficients undetermined.
  if matrixRank(design) < design.shape[1]:
    raise newException(
      ValueError, procName & " requires linearly independent predictor columns"
    )

proc diagonalOfCrossProductInverse(design: NDArray[float]): NDArray[float] =
  ## The diagonal of inverse(X'X), for coefficient variances. With X = QR,
  ## inverse(X'X) = inverse(R) inverse(R)', whose diagonal is the row sums
  ## of squares of inverse(R). This avoids forming X'X, which squares the
  ## condition number.
  let rInverse = inv(qr(design).r)
  result = sum(rInverse * rInverse, axis = 1)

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
  result = OrdinaryLeastSquaresResult(hasAddedIntercept: addIntercept)
  let design =
    buildDesignMatrix(predictors, response, addIntercept, "ordinaryLeastSquares")
  let observationCount = design.shape[0]
  let coefficientCount = design.shape[1]
  let responseValues = response.astype(float)
  if hasNaN(design) or hasNaN(responseValues):
    let allNaN = full([coefficientCount], NaN)
    result.coefficients = allNaN
    result.standardErrors = allNaN
    result.tStatistics = allNaN
    result.pValues = allNaN
    return
  requireFullColumnRank(design, "ordinaryLeastSquares")

  let coefficients = lstsq(design, responseValues)
  let residuals = responseValues - matmul(design, coefficients)
  let residualSumOfSquares = sum(residuals * residuals)
  let residualDegreesOfFreedom = float(observationCount - coefficientCount)
  let residualVariance = residualSumOfSquares / residualDegreesOfFreedom

  # Var(coefficients) = residual variance * inverse(X'X)
  let standardErrors = sqrt(diagonalOfCrossProductInverse(design) * residualVariance)
  let tStatistics = coefficients / standardErrors
  var pValues = newSeq[float](coefficientCount)
  for index in 0 ..< coefficientCount:
    pValues[index] = pValueFromT(tStatistics[index], residualDegreesOfFreedom, twoSided)

  let hasIntercept = hasConstantColumn(design)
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

proc predict*[T: SomeNumber](
    model: OrdinaryLeastSquaresResult, predictors: NDArray[T]
): NDArray[float] =
  ## The fitted model's predictions for new observations:
  ## `intercept + predictors * coefficients`. `predictors` is laid out as
  ## for fitting, without the intercept column, which is added again if the
  ## fit added one. Matches statsmodels' `RegressionResults.predict(design)`.
  ##
  ## A NaN in a row of `predictors`, or a model fitted to data with a NaN,
  ## gives NaN. Raises a `ValueError` if the number of predictor columns
  ## differs from the fit's.
  let design = predictionDesign(predictors, model.coefficients, model.hasAddedIntercept)
  result = matmul(design, model.coefficients)

# ---------------------------------------------------------------------------
# Generalized linear models
# ---------------------------------------------------------------------------

type
  GeneralizedLinearModelResult* = object
    ## The arrays have one element per coefficient, in the same order as
    ## `OrdinaryLeastSquaresResult`'s: the intercept first, if added.
    coefficients*: NDArray[float]
    standardErrors*: NDArray[float]
    zStatistics*: NDArray[float]
    pValues*: NDArray[float] ## two-sided, testing whether each coefficient is zero
    deviance*: float = NaN
    nullDeviance*: float = NaN ## the deviance of the model without predictors
    logLikelihood*: float = NaN
    aic*: float = NaN ## Akaike information criterion: 2p - 2 logLikelihood
    residualDegreesOfFreedom*: float = NaN
    iterations*: int ## iteratively reweighted least squares steps taken
    converged*: bool
    perfectSeparation*: bool
      ## for `logisticRegression`, true when the fitted probabilities match
      ## every response, so the coefficients are not meaningful
    family: ModelFamily
    hasAddedIntercept: bool

  ModelFamily = enum
    ## The response distribution, each with its canonical link function.
    binomialFamily ## logit link
    poissonFamily ## log link

proc meanFromLinearPredictor(family: ModelFamily, linearPredictor: float): float =
  ## The inverse of the link function.
  case family
  of binomialFamily:
    # Kept away from 0 and 1, where the logit and the weights break down;
    # statsmodels clips the same way.
    result =
      clamp(1.0 / (1.0 + exp(-linearPredictor)), epsilon(float), 1.0 - epsilon(float))
  of poissonFamily:
    result = exp(linearPredictor)

proc linkFunction(family: ModelFamily, mean: float): float =
  case family
  of binomialFamily:
    result = ln(mean / (1.0 - mean))
  of poissonFamily:
    result = ln(mean)

proc varianceFunction(family: ModelFamily, mean: float): float =
  ## The variance of a response with this mean. For a canonical link it is
  ## also the weight given to the observation in each least-squares step.
  case family
  of binomialFamily:
    result = mean * (1.0 - mean)
  of poissonFamily:
    result = mean

proc xLogXOverY(x, y: float): float =
  ## x ln(x / y), taken as 0 when x is 0.
  if x == 0.0:
    result = 0.0
  else:
    result = x * ln(x / y)

proc modelDeviance(family: ModelFamily, response, means: seq[float]): float =
  ## Twice the gap in log-likelihood between a model fitting every response
  ## exactly and the model with these means.
  result = 0.0
  for index in 0 ..< response.len:
    let observed = response[index]
    let expected = means[index]
    case family
    of binomialFamily:
      result +=
        xLogXOverY(observed, expected) + xLogXOverY(1.0 - observed, 1.0 - expected)
    of poissonFamily:
      result += xLogXOverY(observed, expected) - (observed - expected)
  result *= 2.0

proc modelLogLikelihood(family: ModelFamily, response, means: seq[float]): float =
  result = 0.0
  for index in 0 ..< response.len:
    let observed = response[index]
    let expected = means[index]
    case family
    of binomialFamily:
      result += observed * ln(expected) + (1.0 - observed) * ln(1.0 - expected)
    of poissonFamily:
      result += observed * ln(expected) - expected - lgamma(observed + 1.0)

proc startingMean(family: ModelFamily, observed, responseMean: float): float =
  ## The means the iterations start from, as in statsmodels.
  case family
  of binomialFamily:
    result = (observed + 0.5) / 2.0
  of poissonFamily:
    result = (observed + responseMean) / 2.0

proc requireValidIterationSettings(
    maxIterations: int, tolerance: float, procName: string
) =
  if maxIterations < 1:
    raise newException(
      ValueError,
      procName & " requires maxIterations of at least 1, got " & $maxIterations,
    )
  if isNaN(tolerance) or tolerance < 0.0:
    raise newException(
      ValueError, procName & " requires a non-negative tolerance, got " & $tolerance
    )

proc fitGeneralizedLinearModel(
    design: NDArray[float],
    responseValues: NDArray[float],
    family: ModelFamily,
    addIntercept: bool,
    maxIterations: int,
    tolerance: float,
): GeneralizedLinearModelResult =
  ## Iteratively reweighted least squares: each step is a weighted
  ## least-squares fit of a linearised response, repeated until the deviance
  ## changes by no more than `tolerance`, as statsmodels' `GLM.fit` does.
  # Nim does not apply the field defaults to `result` by itself.
  result = GeneralizedLinearModelResult(family: family, hasAddedIntercept: addIntercept)
  let observationCount = design.shape[0]
  let coefficientCount = design.shape[1]
  let response = responseValues.toSeq()
  let responseMean = mean(responseValues)

  var means = newSeq[float](observationCount)
  var linearPredictor = newSeq[float](observationCount)
  for index in 0 ..< observationCount:
    means[index] = startingMean(family, response[index], responseMean)
    linearPredictor[index] = linkFunction(family, means[index])
  var deviance = modelDeviance(family, response, means)
  var coefficients = zeros[float](coefficientCount)
  var weightedDesign: NDArray[float]

  for iteration in 1 .. maxIterations:
    var weightRoots = newSeq[float](observationCount)
    var weightedResponse = newSeq[float](observationCount)
    for index in 0 ..< observationCount:
      let weight = varianceFunction(family, means[index])
      weightRoots[index] = sqrt(weight)
      let workingResponse =
        linearPredictor[index] + (response[index] - means[index]) / weight
      weightedResponse[index] = workingResponse * weightRoots[index]
    weightedDesign = design * toNDArray(weightRoots).reshape(observationCount, 1)
    coefficients = lstsq(weightedDesign, toNDArray(weightedResponse))
    linearPredictor = matmul(design, coefficients).toSeq()
    for index in 0 ..< observationCount:
      means[index] = meanFromLinearPredictor(family, linearPredictor[index])
    let previousDeviance = deviance
    deviance = modelDeviance(family, response, means)
    result.iterations = iteration
    if abs(deviance - previousDeviance) <= tolerance:
      result.converged = true
      break

  # The coefficient covariance is inverse(X'WX), with the weights of the
  # last step, as statsmodels does; for these families the dispersion is
  # fixed at 1.
  let standardErrors = sqrt(diagonalOfCrossProductInverse(weightedDesign))
  let zStatistics = coefficients / standardErrors
  var pValues = newSeq[float](coefficientCount)
  for index in 0 ..< coefficientCount:
    pValues[index] = 2.0 * normalSurvival(abs(zStatistics[index]))

  # The null model has no predictors: the intercept alone if the model has
  # one, otherwise nothing, so every mean comes from a linear predictor of 0.
  let modelHasIntercept = hasConstantColumn(design)
  var nullMeans = newSeq[float](observationCount)
  for index in 0 ..< observationCount:
    if modelHasIntercept:
      nullMeans[index] = responseMean
    else:
      nullMeans[index] = meanFromLinearPredictor(family, 0.0)

  result.coefficients = coefficients
  result.standardErrors = standardErrors
  result.zStatistics = zStatistics
  result.pValues = toNDArray(pValues)
  result.deviance = deviance
  result.nullDeviance = modelDeviance(family, response, nullMeans)
  result.logLikelihood = modelLogLikelihood(family, response, means)
  result.aic = 2.0 * float(coefficientCount) - 2.0 * result.logLikelihood
  result.residualDegreesOfFreedom = float(observationCount - coefficientCount)
  if family == binomialFamily:
    # The tolerances of numpy's allclose, which statsmodels uses for its
    # perfect separation check.
    result.perfectSeparation = true
    for index in 0 ..< observationCount:
      if abs(means[index] - response[index]) > 1e-8 + 1e-5 * response[index]:
        result.perfectSeparation = false
        break

proc nanModelResult(
    coefficientCount: int, family: ModelFamily, addIntercept: bool
): GeneralizedLinearModelResult =
  result = GeneralizedLinearModelResult(family: family, hasAddedIntercept: addIntercept)
  let allNaN = full([coefficientCount], NaN)
  result.coefficients = allNaN
  result.standardErrors = allNaN
  result.zStatistics = allNaN
  result.pValues = allNaN

proc logisticRegression*[T, U: SomeNumber](
    predictors: NDArray[T],
    response: NDArray[U],
    addIntercept = true,
    maxIterations = 100,
    tolerance = 1e-8,
): GeneralizedLinearModelResult =
  ## Fits the probability that `response` is 1 as
  ## `1 / (1 + exp(-(intercept + predictors * coefficients)))`, by maximum
  ## likelihood. `response` holds 0s and 1s; `predictors` is laid out as for
  ## `ordinaryLeastSquares`. Each coefficient (a change in log-odds) gets a
  ## standard error, a z statistic and a two-sided p-value from the normal
  ## distribution.
  ##
  ## Matches `statsmodels.api.GLM(response, design,
  ## family=sm.families.Binomial()).fit()`, where `design` is
  ## `sm.add_constant(predictors)` when `addIntercept` is true.
  ##
  ## When a combination of predictors separates the 0s from the 1s exactly,
  ## the coefficients grow without bound until the deviance stops changing.
  ## `perfectSeparation` is then true and the coefficients, standard errors
  ## and p-values are not meaningful; statsmodels warns in the same case.
  ##
  ## A NaN in the input makes every coefficient array NaN. Raises a
  ## `ValueError` if `response` holds anything other than 0 and 1, if there
  ## are not more observations than coefficients, if the predictors are
  ## linearly dependent, if `maxIterations` is less than 1 or if `tolerance`
  ## is negative or NaN.
  requireValidIterationSettings(maxIterations, tolerance, "logisticRegression")
  let design =
    buildDesignMatrix(predictors, response, addIntercept, "logisticRegression")
  let responseValues = response.astype(float)
  if hasNaN(design) or hasNaN(responseValues):
    return nanModelResult(design.shape[1], binomialFamily, addIntercept)
  for value in responseValues:
    if value != 0.0 and value != 1.0:
      raise newException(
        ValueError, "logisticRegression requires a response of 0s and 1s, got " & $value
      )
  requireFullColumnRank(design, "logisticRegression")
  result = fitGeneralizedLinearModel(
    design, responseValues, binomialFamily, addIntercept, maxIterations, tolerance
  )

proc poissonRegression*[T, U: SomeNumber](
    predictors: NDArray[T],
    response: NDArray[U],
    addIntercept = true,
    maxIterations = 100,
    tolerance = 1e-8,
): GeneralizedLinearModelResult =
  ## Fits the expected count of `response` as
  ## `exp(intercept + predictors * coefficients)`, by maximum likelihood.
  ## `response` holds counts; `predictors` is laid out as for
  ## `ordinaryLeastSquares`. Each coefficient (a change in log expected
  ## count) gets a standard error, a z statistic and a two-sided p-value
  ## from the normal distribution.
  ##
  ## Matches `statsmodels.api.GLM(response, design,
  ## family=sm.families.Poisson()).fit()`, where `design` is
  ## `sm.add_constant(predictors)` when `addIntercept` is true.
  ##
  ## A NaN in the input makes every coefficient array NaN. Raises a
  ## `ValueError` if `response` has a negative value or is all zeros, if
  ## there are not more observations than coefficients, if the predictors
  ## are linearly dependent, if `maxIterations` is less than 1 or if
  ## `tolerance` is negative or NaN.
  requireValidIterationSettings(maxIterations, tolerance, "poissonRegression")
  let design =
    buildDesignMatrix(predictors, response, addIntercept, "poissonRegression")
  let responseValues = response.astype(float)
  if hasNaN(design) or hasNaN(responseValues):
    return nanModelResult(design.shape[1], poissonFamily, addIntercept)
  for value in responseValues:
    if value < 0.0:
      raise newException(
        ValueError, "poissonRegression requires a non-negative response, got " & $value
      )
  if max(responseValues) == 0.0:
    # The fitted counts would all have to be 0, which no finite coefficients
    # give: the intercept heads to minus infinity.
    raise
      newException(ValueError, "poissonRegression requires at least one positive count")
  requireFullColumnRank(design, "poissonRegression")
  result = fitGeneralizedLinearModel(
    design, responseValues, poissonFamily, addIntercept, maxIterations, tolerance
  )

proc predict*[T: SomeNumber](
    model: GeneralizedLinearModelResult, predictors: NDArray[T], linear = false
): NDArray[float] =
  ## The fitted model's predictions for new observations: probabilities for
  ## `logisticRegression`, expected counts for `poissonRegression`.
  ## `predictors` is laid out as for fitting, without the intercept column,
  ## which is added again if the fit added one. With `linear` true, returns
  ## the linear predictor `intercept + predictors * coefficients` instead:
  ## the log-odds, or the log expected count.
  ##
  ## Matches statsmodels' `GLMResults.predict(design)`, or
  ## `predict(design, which="linear")`.
  ##
  ## A NaN in a row of `predictors`, or a model fitted to data with a NaN,
  ## gives NaN. Raises a `ValueError` if the number of predictor columns
  ## differs from the fit's.
  let design = predictionDesign(predictors, model.coefficients, model.hasAddedIntercept)
  let linearPredictor = matmul(design, model.coefficients)
  if linear:
    return linearPredictor
  result = linearPredictor.map(
    proc(value: float): float =
      meanFromLinearPredictor(model.family, value)
  )
