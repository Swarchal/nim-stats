## Probability distributions.
##
## Each continuous distribution has four procs:
## - `...Pdf(value, ...)`: probability density at `value`
## - `...Cdf(value, ...)`: probability of a result less than or equal to `value`
## - `...Survival(value, ...)`: probability of a result greater than `value`,
##   i.e. `1 - cdf`, but accurate when that probability is tiny
## - `...Quantile(probability, ...)`: the inverse of the cdf
##
## Discrete distributions have `...Pmf(k, ...)`, `...Cdf(k, ...)` and
## `...Survival(k, ...)`.
##
## Every proc also accepts a `num` array in place of its first argument, and
## then returns an array of the same shape with the proc applied to each
## element, like `scipy.stats`:
##
## ```nim
## echo normalCdf(linspace(-2.0, 2.0, 5))
## # array([0.0227501, 0.158655, 0.5, 0.841345, 0.97725])
## ```
##
## Invalid parameters (for example a negative standard deviation) raise a
## `ValueError`. A NaN value gives a NaN result.

import std/math
import num
import ./special

proc requirePositive(parameter: float, name: string) =
  if parameter.isNaN or parameter <= 0.0:
    raise newException(ValueError, name & " must be positive, got " & $parameter)

proc requireProbability(probability: float) =
  if probability.isNaN or probability < 0.0 or probability > 1.0:
    raise newException(
      ValueError, "probability must be between 0 and 1, got " & $probability
    )

# ---------------------------------------------------------------------------
# Finding quantiles numerically
# ---------------------------------------------------------------------------

proc tailProbabilityAt(
    cdf, survival: proc(value: float): float, value: float, useSurvival: bool
): float =
  if useSurvival:
    result = survival(value)
  else:
    result = cdf(value)

proc isLeftOfAnswer(tailProbability, target: float, useSurvival: bool): bool =
  ## Whether a point with this tail probability lies to the left of the
  ## quantile being searched for. A cdf rises from left to right; a survival
  ## function falls.
  if useSurvival:
    result = tailProbability > target
  else:
    result = tailProbability < target

proc isRightOfAnswer(tailProbability, target: float, useSurvival: bool): bool =
  ## Whether a point with this tail probability lies to the right of the
  ## quantile being searched for.
  if useSurvival:
    result = tailProbability < target
  else:
    result = tailProbability > target

proc findQuantileByBisection(
    cdf, survival: proc(value: float): float, probability, lowerBound, upperBound: float
): float =
  ## Finds the `probability` quantile by repeatedly halving the interval
  ## [lowerBound, upperBound], which is widened first if it does not already
  ## contain the answer.
  ##
  ## Quantiles above the median are found from the survival function, with
  ## target 1 - probability, since near 1 a cdf is computed as `1 - tail` and
  ## loses precision.
  let useSurvival = probability > 0.5
  let target = (if useSurvival: 1.0 - probability else: probability)
  var lower = lowerBound
  var upper = upperBound
  while isRightOfAnswer(
    tailProbabilityAt(cdf, survival, lower, useSurvival), target, useSurvival
  )
  :
    lower = lower - 2.0 * abs(lower) - 1.0
  while isLeftOfAnswer(
    tailProbabilityAt(cdf, survival, upper, useSurvival), target, useSurvival
  )
  :
    upper = upper + 2.0 * abs(upper) + 1.0
  for _ in 1 .. 2000:
    let middle = (lower + upper) / 2.0
    # Stop once the interval cannot be divided any further.
    if middle == lower or middle == upper:
      break
    let tailProbability = tailProbabilityAt(cdf, survival, middle, useSurvival)
    if isLeftOfAnswer(tailProbability, target, useSurvival):
      lower = middle
    else:
      upper = middle
  result = (lower + upper) / 2.0

# ---------------------------------------------------------------------------
# Normal distribution
# ---------------------------------------------------------------------------

proc normalPdf*(value: float, mean = 0.0, standardDeviation = 1.0): float =
  requirePositive(standardDeviation, "standardDeviation")
  let zScore = (value - mean) / standardDeviation
  result = exp(-0.5 * zScore * zScore) / (standardDeviation * sqrt(2.0 * PI))

proc normalCdf*(value: float, mean = 0.0, standardDeviation = 1.0): float =
  requirePositive(standardDeviation, "standardDeviation")
  let zScore = (value - mean) / standardDeviation
  result = 0.5 * erfc(-zScore / sqrt(2.0))

proc normalSurvival*(value: float, mean = 0.0, standardDeviation = 1.0): float =
  requirePositive(standardDeviation, "standardDeviation")
  let zScore = (value - mean) / standardDeviation
  result = 0.5 * erfc(zScore / sqrt(2.0))

proc evaluatePolynomial(coefficients: openArray[float], variable: float): float =
  ## Evaluates c[0] * x^(n-1) + c[1] * x^(n-2) + ... + c[n-1] using
  ## Horner's method.
  result = 0.0
  for coefficient in coefficients:
    result = result * variable + coefficient

proc standardNormalQuantile(probability: float): float =
  ## Peter Acklam's rational approximation (relative error about 1e-9),
  ## followed by one step of Halley's method to reach full precision.
  const
    centralNumerator = [
      -3.969683028665376e+01, 2.209460984245205e+02, -2.759285104469687e+02,
      1.383577518672690e+02, -3.066479806614716e+01, 2.506628277459239e+00,
    ]
    centralDenominator = [
      -5.447609879822406e+01, 1.615858368580409e+02, -1.556989798598866e+02,
      6.680131188771972e+01, -1.328068155288572e+01, 1.0,
    ]
    tailNumerator = [
      -7.784894002430293e-03, -3.223964580411365e-01, -2.400758277161838e+00,
      -2.549732539343734e+00, 4.374664141464968e+00, 2.938163982698783e+00,
    ]
    tailDenominator = [
      7.784695709041462e-03, 3.224671290700398e-01, 2.445134137142996e+00,
      3.754408661907416e+00, 1.0,
    ]
    lowTailEnd = 0.02425

  if probability == 0.0:
    return -Inf
  if probability == 1.0:
    return Inf
  # The distribution is symmetric. Working in the lower half keeps the
  # refinement step below accurate, as the cdf loses precision near 1.
  if probability > 0.5:
    return -standardNormalQuantile(1.0 - probability)

  var estimate: float
  if probability < lowTailEnd:
    let tailVariable = sqrt(-2.0 * ln(probability))
    estimate =
      evaluatePolynomial(tailNumerator, tailVariable) /
      evaluatePolynomial(tailDenominator, tailVariable)
  else:
    let centered = probability - 0.5
    let centeredSquared = centered * centered
    estimate =
      centered * evaluatePolynomial(centralNumerator, centeredSquared) /
      evaluatePolynomial(centralDenominator, centeredSquared)

  # Refine with Halley's method.
  let error = normalCdf(estimate) - probability
  let correction = error * sqrt(2.0 * PI) * exp(estimate * estimate / 2.0)
  result = estimate - correction / (1.0 + estimate * correction / 2.0)

proc normalQuantile*(probability: float, mean = 0.0, standardDeviation = 1.0): float =
  requireProbability(probability)
  requirePositive(standardDeviation, "standardDeviation")
  result = mean + standardDeviation * standardNormalQuantile(probability)

# ---------------------------------------------------------------------------
# Student's t distribution
# ---------------------------------------------------------------------------

proc studentTLogNormaliser(degreesOfFreedom: float): float =
  ## The logarithm of the density's constant factor. The array version of
  ## `studentTPdf` computes it once rather than once per element.
  result =
    lgamma((degreesOfFreedom + 1.0) / 2.0) - lgamma(degreesOfFreedom / 2.0) -
    0.5 * ln(degreesOfFreedom * PI)

proc studentTPdfGivenLogNormaliser(
    value: float, degreesOfFreedom: float, logNormaliser: float
): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  let logDensity =
    logNormaliser -
    (degreesOfFreedom + 1.0) / 2.0 * ln(1.0 + value * value / degreesOfFreedom)
  result = exp(logDensity)

proc studentTPdf*(value: float, degreesOfFreedom: float): float =
  result = studentTPdfGivenLogNormaliser(
    value, degreesOfFreedom, studentTLogNormaliser(degreesOfFreedom)
  )

proc studentTCdf*(value: float, degreesOfFreedom: float): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  # Above this many degrees of freedom the exact formula below loses
  # precision (its error grows with the degrees of freedom), while this
  # corrected normal approximation, also used by R's `pt`, has an error that
  # shrinks with the square of the degrees of freedom (Abramowitz and
  # Stegun 26.7.8).
  const normalApproximationThreshold = 1e8
  if degreesOfFreedom > normalApproximationThreshold:
    # Infinite values would give Inf / Inf in the formula below.
    if abs(value) == Inf:
      return (if value > 0.0: 1.0 else: 0.0)
    let correction = 1.0 / (4.0 * degreesOfFreedom)
    return normalCdf(
      value * (1.0 - correction) / sqrt(1.0 + value * value * 2.0 * correction)
    )
  # Probability of a result further from zero than |value| on one side.
  # Both the limit and its complement are passed, as for large degrees of
  # freedom the limit is very close to 1.
  let denominator = degreesOfFreedom + value * value
  let tailProbability =
    0.5 *
    regularizedIncompleteBeta(
      degreesOfFreedom / 2.0,
      0.5,
      degreesOfFreedom / denominator,
      value * value / denominator,
    )
  if value >= 0.0:
    result = 1.0 - tailProbability
  else:
    result = tailProbability

proc studentTSurvival*(value: float, degreesOfFreedom: float): float =
  # The distribution is symmetric about zero.
  result = studentTCdf(-value, degreesOfFreedom)

proc studentTQuantile*(probability: float, degreesOfFreedom: float): float =
  requireProbability(probability)
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  if probability == 0.0:
    return -Inf
  if probability == 1.0:
    return Inf
  if probability == 0.5:
    return 0.0
  let cdf = proc(value: float): float =
    studentTCdf(value, degreesOfFreedom)
  let survival = proc(value: float): float =
    studentTSurvival(value, degreesOfFreedom)
  result = findQuantileByBisection(cdf, survival, probability, -1.0, 1.0)

# ---------------------------------------------------------------------------
# Chi-squared distribution
# ---------------------------------------------------------------------------

proc chiSquaredLogNormaliser(degreesOfFreedom: float): float =
  ## The logarithm of the density's constant divisor. The array version of
  ## `chiSquaredPdf` computes it once rather than once per element.
  let halfDegreesOfFreedom = degreesOfFreedom / 2.0
  result = halfDegreesOfFreedom * ln(2.0) + lgamma(halfDegreesOfFreedom)

proc chiSquaredPdfGivenLogNormaliser(
    value: float, degreesOfFreedom: float, logNormaliser: float
): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  if value < 0.0:
    return 0.0
  if value == 0.0:
    if degreesOfFreedom < 2.0:
      return Inf
    elif degreesOfFreedom == 2.0:
      return 0.5
    else:
      return 0.0
  let halfDegreesOfFreedom = degreesOfFreedom / 2.0
  let logDensity =
    (halfDegreesOfFreedom - 1.0) * ln(value) - value / 2.0 - logNormaliser
  result = exp(logDensity)

proc chiSquaredPdf*(value: float, degreesOfFreedom: float): float =
  result = chiSquaredPdfGivenLogNormaliser(
    value, degreesOfFreedom, chiSquaredLogNormaliser(degreesOfFreedom)
  )

proc chiSquaredCdf*(value: float, degreesOfFreedom: float): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  if value <= 0.0:
    return 0.0
  result = regularizedLowerIncompleteGamma(degreesOfFreedom / 2.0, value / 2.0)

proc chiSquaredSurvival*(value: float, degreesOfFreedom: float): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  if value <= 0.0:
    return 1.0
  result = regularizedUpperIncompleteGamma(degreesOfFreedom / 2.0, value / 2.0)

proc chiSquaredQuantile*(probability: float, degreesOfFreedom: float): float =
  requireProbability(probability)
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  if probability == 0.0:
    return 0.0
  if probability == 1.0:
    return Inf
  let cdf = proc(value: float): float =
    chiSquaredCdf(value, degreesOfFreedom)
  let survival = proc(value: float): float =
    chiSquaredSurvival(value, degreesOfFreedom)
  result = findQuantileByBisection(cdf, survival, probability, 0.0, degreesOfFreedom)

# ---------------------------------------------------------------------------
# F distribution
# ---------------------------------------------------------------------------

proc fLogNormaliser(
    numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): float =
  ## The logarithm of the density's constant divisor. The array version of
  ## `fPdf` computes it once rather than once per element.
  result = logBeta(numeratorDegreesOfFreedom / 2.0, denominatorDegreesOfFreedom / 2.0)

proc fPdfGivenLogNormaliser(
    value: float,
    numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float,
    logNormaliser: float,
): float =
  requirePositive(numeratorDegreesOfFreedom, "numeratorDegreesOfFreedom")
  requirePositive(denominatorDegreesOfFreedom, "denominatorDegreesOfFreedom")
  if value < 0.0:
    return 0.0
  if value == 0.0:
    if numeratorDegreesOfFreedom < 2.0:
      return Inf
    elif numeratorDegreesOfFreedom == 2.0:
      return 1.0
    else:
      return 0.0
  let scaledValue = numeratorDegreesOfFreedom * value
  let logDensity =
    0.5 * (
      numeratorDegreesOfFreedom * ln(scaledValue) +
      denominatorDegreesOfFreedom * ln(denominatorDegreesOfFreedom) -
      (numeratorDegreesOfFreedom + denominatorDegreesOfFreedom) *
      ln(scaledValue + denominatorDegreesOfFreedom)
    ) - ln(value) - logNormaliser
  result = exp(logDensity)

proc fPdf*(
    value: float, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): float =
  result = fPdfGivenLogNormaliser(
    value,
    numeratorDegreesOfFreedom,
    denominatorDegreesOfFreedom,
    fLogNormaliser(numeratorDegreesOfFreedom, denominatorDegreesOfFreedom),
  )

proc fCdf*(
    value: float, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): float =
  requirePositive(numeratorDegreesOfFreedom, "numeratorDegreesOfFreedom")
  requirePositive(denominatorDegreesOfFreedom, "denominatorDegreesOfFreedom")
  if value <= 0.0:
    return 0.0
  let scaledValue = numeratorDegreesOfFreedom * value
  let denominator = scaledValue + denominatorDegreesOfFreedom
  result = regularizedIncompleteBeta(
    numeratorDegreesOfFreedom / 2.0,
    denominatorDegreesOfFreedom / 2.0,
    scaledValue / denominator,
    denominatorDegreesOfFreedom / denominator,
  )

proc fSurvival*(
    value: float, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): float =
  requirePositive(numeratorDegreesOfFreedom, "numeratorDegreesOfFreedom")
  requirePositive(denominatorDegreesOfFreedom, "denominatorDegreesOfFreedom")
  if value <= 0.0:
    return 1.0
  # Uses the symmetry I_x(a, b) = 1 - I_(1-x)(b, a) rather than 1 - fCdf.
  let scaledValue = numeratorDegreesOfFreedom * value
  let denominator = scaledValue + denominatorDegreesOfFreedom
  result = regularizedIncompleteBeta(
    denominatorDegreesOfFreedom / 2.0,
    numeratorDegreesOfFreedom / 2.0,
    denominatorDegreesOfFreedom / denominator,
    scaledValue / denominator,
  )

proc fQuantile*(
    probability: float, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): float =
  requireProbability(probability)
  requirePositive(numeratorDegreesOfFreedom, "numeratorDegreesOfFreedom")
  requirePositive(denominatorDegreesOfFreedom, "denominatorDegreesOfFreedom")
  if probability == 0.0:
    return 0.0
  if probability == 1.0:
    return Inf
  let cdf = proc(value: float): float =
    fCdf(value, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom)
  let survival = proc(value: float): float =
    fSurvival(value, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom)
  result = findQuantileByBisection(cdf, survival, probability, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Gamma distribution
# ---------------------------------------------------------------------------

proc requireValidGammaParameters(shape, scale: float) =
  requirePositive(shape, "shape")
  requirePositive(scale, "scale")

proc gammaPdf*(value: float, shape: float, scale = 1.0): float =
  ## The gamma distribution with the given `shape` and `scale`, matching
  ## `scipy.stats.gamma(shape, scale=scale)`. Its mean is `shape * scale`.
  requireValidGammaParameters(shape, scale)
  if value < 0.0:
    return 0.0
  if value == 0.0:
    if shape < 1.0:
      return Inf
    elif shape == 1.0:
      return 1.0 / scale
    else:
      return 0.0
  let scaledValue = value / scale
  let logDensity =
    (shape - 1.0) * ln(scaledValue) - scaledValue - lgamma(shape) - ln(scale)
  result = exp(logDensity)

proc gammaCdf*(value: float, shape: float, scale = 1.0): float =
  requireValidGammaParameters(shape, scale)
  if value <= 0.0:
    return 0.0
  result = regularizedLowerIncompleteGamma(shape, value / scale)

proc gammaSurvival*(value: float, shape: float, scale = 1.0): float =
  requireValidGammaParameters(shape, scale)
  if value <= 0.0:
    return 1.0
  result = regularizedUpperIncompleteGamma(shape, value / scale)

proc gammaQuantile*(probability: float, shape: float, scale = 1.0): float =
  requireProbability(probability)
  requireValidGammaParameters(shape, scale)
  if probability == 0.0:
    return 0.0
  if probability == 1.0:
    return Inf
  let cdf = proc(value: float): float =
    gammaCdf(value, shape, scale)
  let survival = proc(value: float): float =
    gammaSurvival(value, shape, scale)
  result = findQuantileByBisection(cdf, survival, probability, 0.0, shape * scale)

# ---------------------------------------------------------------------------
# Beta distribution
# ---------------------------------------------------------------------------

proc requireValidBetaParameters(shapeA, shapeB: float) =
  requirePositive(shapeA, "shapeA")
  requirePositive(shapeB, "shapeB")

proc betaPdf*(value: float, shapeA, shapeB: float): float =
  ## The beta distribution on `[0, 1]`, matching
  ## `scipy.stats.beta(shapeA, shapeB)`. Its mean is
  ## `shapeA / (shapeA + shapeB)`.
  requireValidBetaParameters(shapeA, shapeB)
  if value < 0.0 or value > 1.0:
    return 0.0
  if value == 0.0:
    if shapeA < 1.0:
      return Inf
    elif shapeA == 1.0:
      return shapeB
    else:
      return 0.0
  if value == 1.0:
    if shapeB < 1.0:
      return Inf
    elif shapeB == 1.0:
      return shapeA
    else:
      return 0.0
  let logDensity =
    (shapeA - 1.0) * ln(value) + (shapeB - 1.0) * ln(1.0 - value) -
    logBeta(shapeA, shapeB)
  result = exp(logDensity)

proc betaCdf*(value: float, shapeA, shapeB: float): float =
  requireValidBetaParameters(shapeA, shapeB)
  if value <= 0.0:
    return 0.0
  if value >= 1.0:
    return 1.0
  result = regularizedIncompleteBeta(shapeA, shapeB, value, 1.0 - value)

proc betaSurvival*(value: float, shapeA, shapeB: float): float =
  requireValidBetaParameters(shapeA, shapeB)
  if value <= 0.0:
    return 1.0
  if value >= 1.0:
    return 0.0
  # Uses the symmetry I_x(a, b) = 1 - I_(1-x)(b, a) rather than 1 - betaCdf.
  result = regularizedIncompleteBeta(shapeB, shapeA, 1.0 - value, value)

proc betaQuantile*(probability: float, shapeA, shapeB: float): float =
  requireProbability(probability)
  requireValidBetaParameters(shapeA, shapeB)
  if probability == 0.0:
    return 0.0
  if probability == 1.0:
    return 1.0
  let cdf = proc(value: float): float =
    betaCdf(value, shapeA, shapeB)
  let survival = proc(value: float): float =
    betaSurvival(value, shapeA, shapeB)
  result = findQuantileByBisection(cdf, survival, probability, 0.0, 1.0)

# ---------------------------------------------------------------------------
# Uniform distribution
# ---------------------------------------------------------------------------

proc requireValidUniformBounds(lower, upper: float) =
  if not (lower < upper):
    raise newException(ValueError, "lower must be less than upper")

proc uniformPdf*(value: float, lower = 0.0, upper = 1.0): float =
  requireValidUniformBounds(lower, upper)
  if value.isNaN:
    result = NaN
  elif value >= lower and value <= upper:
    result = 1.0 / (upper - lower)
  else:
    result = 0.0

proc uniformCdf*(value: float, lower = 0.0, upper = 1.0): float =
  requireValidUniformBounds(lower, upper)
  if value <= lower:
    result = 0.0
  elif value >= upper:
    result = 1.0
  else:
    result = (value - lower) / (upper - lower)

proc uniformSurvival*(value: float, lower = 0.0, upper = 1.0): float =
  requireValidUniformBounds(lower, upper)
  if value <= lower:
    result = 1.0
  elif value >= upper:
    result = 0.0
  else:
    result = (upper - value) / (upper - lower)

proc uniformQuantile*(probability: float, lower = 0.0, upper = 1.0): float =
  requireProbability(probability)
  requireValidUniformBounds(lower, upper)
  result = lower + probability * (upper - lower)

# ---------------------------------------------------------------------------
# Exponential distribution
# ---------------------------------------------------------------------------

proc exponentialPdf*(value: float, rate = 1.0): float =
  requirePositive(rate, "rate")
  if value < 0.0:
    result = 0.0
  else:
    result = rate * exp(-rate * value)

proc exponentialCdf*(value: float, rate = 1.0): float =
  requirePositive(rate, "rate")
  if value <= 0.0:
    result = 0.0
  else:
    result = 1.0 - exp(-rate * value)

proc exponentialSurvival*(value: float, rate = 1.0): float =
  requirePositive(rate, "rate")
  if value <= 0.0:
    result = 1.0
  else:
    result = exp(-rate * value)

proc exponentialQuantile*(probability: float, rate = 1.0): float =
  requireProbability(probability)
  requirePositive(rate, "rate")
  if probability == 1.0:
    return Inf
  result = -ln(1.0 - probability) / rate

# ---------------------------------------------------------------------------
# Log-normal distribution
# ---------------------------------------------------------------------------

proc requireValidLogNormalParameters(logStandardDeviation, scale: float) =
  requirePositive(logStandardDeviation, "logStandardDeviation")
  requirePositive(scale, "scale")

proc logNormalPdf*(value: float, logStandardDeviation: float, scale = 1.0): float =
  ## The log-normal distribution: `ln(value)` is normally distributed with
  ## standard deviation `logStandardDeviation` and mean `ln(scale)`.
  ## Matches `scipy.stats.lognorm(logStandardDeviation, scale=scale)`, where
  ## scipy calls `logStandardDeviation` the shape parameter `s`.
  requireValidLogNormalParameters(logStandardDeviation, scale)
  if value <= 0.0:
    return 0.0
  let zScore = ln(value / scale) / logStandardDeviation
  result = exp(-0.5 * zScore * zScore) / (logStandardDeviation * value * sqrt(2.0 * PI))

proc logNormalCdf*(value: float, logStandardDeviation: float, scale = 1.0): float =
  ## Matches `scipy.stats.lognorm(logStandardDeviation, scale=scale).cdf`.
  requireValidLogNormalParameters(logStandardDeviation, scale)
  if value <= 0.0:
    return 0.0
  let zScore = ln(value / scale) / logStandardDeviation
  result = 0.5 * erfc(-zScore / sqrt(2.0))

proc logNormalSurvival*(value: float, logStandardDeviation: float, scale = 1.0): float =
  ## Matches `scipy.stats.lognorm(logStandardDeviation, scale=scale).sf`.
  requireValidLogNormalParameters(logStandardDeviation, scale)
  if value <= 0.0:
    return 1.0
  let zScore = ln(value / scale) / logStandardDeviation
  result = 0.5 * erfc(zScore / sqrt(2.0))

proc logNormalQuantile*(
    probability: float, logStandardDeviation: float, scale = 1.0
): float =
  ## Matches `scipy.stats.lognorm(logStandardDeviation, scale=scale).ppf`.
  requireProbability(probability)
  requireValidLogNormalParameters(logStandardDeviation, scale)
  result = scale * exp(logStandardDeviation * standardNormalQuantile(probability))

# ---------------------------------------------------------------------------
# Weibull distribution
# ---------------------------------------------------------------------------

proc requireValidWeibullParameters(shape, scale: float) =
  requirePositive(shape, "shape")
  requirePositive(scale, "scale")

proc weibullPdf*(value: float, shape: float, scale = 1.0): float =
  ## The Weibull distribution with the given `shape` and `scale`, matching
  ## `scipy.stats.weibull_min(shape, scale=scale)`. Its cdf is
  ## `1 - exp(-(value / scale) ^ shape)`.
  requireValidWeibullParameters(shape, scale)
  if value < 0.0:
    return 0.0
  if value == 0.0:
    if shape < 1.0:
      return Inf
    elif shape == 1.0:
      return 1.0 / scale
    else:
      return 0.0
  # Infinity would give Inf - Inf in the formula below.
  if value == Inf:
    return 0.0
  let scaledValue = value / scale
  let logDensity =
    ln(shape / scale) + (shape - 1.0) * ln(scaledValue) - pow(scaledValue, shape)
  result = exp(logDensity)

proc weibullCdf*(value: float, shape: float, scale = 1.0): float =
  ## Matches `scipy.stats.weibull_min(shape, scale=scale).cdf`.
  requireValidWeibullParameters(shape, scale)
  if value <= 0.0:
    return 0.0
  result = -expm1(-pow(value / scale, shape))

proc weibullSurvival*(value: float, shape: float, scale = 1.0): float =
  ## Matches `scipy.stats.weibull_min(shape, scale=scale).sf`.
  requireValidWeibullParameters(shape, scale)
  if value <= 0.0:
    return 1.0
  result = exp(-pow(value / scale, shape))

proc weibullQuantile*(probability: float, shape: float, scale = 1.0): float =
  ## Matches `scipy.stats.weibull_min(shape, scale=scale).ppf`.
  requireProbability(probability)
  requireValidWeibullParameters(shape, scale)
  if probability == 1.0:
    return Inf
  result = scale * pow(-log1p(-probability), 1.0 / shape)

# ---------------------------------------------------------------------------
# Cauchy distribution
# ---------------------------------------------------------------------------

proc standardCauchyCdf(zScore: float): float =
  if zScore < 0.0:
    # 0.5 + atan(z) / pi would cancel in the lower tail; for z < 0 it equals
    # atan(-1 / z) / pi, which keeps full precision.
    result = arctan(-1.0 / zScore) / PI
  else:
    result = 0.5 + arctan(zScore) / PI

proc cauchyPdf*(value: float, location = 0.0, scale = 1.0): float =
  ## The Cauchy distribution centred on `location`, matching
  ## `scipy.stats.cauchy(location, scale)`.
  requirePositive(scale, "scale")
  let zScore = (value - location) / scale
  result = 1.0 / (PI * scale * (1.0 + zScore * zScore))

proc cauchyCdf*(value: float, location = 0.0, scale = 1.0): float =
  ## Matches `scipy.stats.cauchy(location, scale).cdf`.
  requirePositive(scale, "scale")
  result = standardCauchyCdf((value - location) / scale)

proc cauchySurvival*(value: float, location = 0.0, scale = 1.0): float =
  ## Matches `scipy.stats.cauchy(location, scale).sf`.
  requirePositive(scale, "scale")
  # The distribution is symmetric about its location.
  result = standardCauchyCdf((location - value) / scale)

proc cauchyQuantile*(probability: float, location = 0.0, scale = 1.0): float =
  ## Matches `scipy.stats.cauchy(location, scale).ppf`. In the tails it uses
  ## `-1 / tan(pi * probability)` rather than `tan(pi * (probability - 0.5))`,
  ## where the subtraction would lose the digits of a tiny probability.
  requireProbability(probability)
  requirePositive(scale, "scale")
  if probability == 0.0:
    return -Inf
  if probability == 1.0:
    return Inf
  var standardQuantile: float
  if probability < 0.25:
    # tan(pi * (p - 0.5)) = -1 / tan(pi * p)
    standardQuantile = -1.0 / tan(PI * probability)
  elif probability > 0.75:
    standardQuantile = 1.0 / tan(PI * (1.0 - probability))
  else:
    standardQuantile = tan(PI * (probability - 0.5))
  result = location + scale * standardQuantile

# ---------------------------------------------------------------------------
# Binomial distribution
# ---------------------------------------------------------------------------

proc requireValidBinomialParameters(trials: int, probability: float) =
  if trials < 0:
    raise newException(ValueError, "trials must not be negative")
  requireProbability(probability)

proc binomialPmf*(successes, trials: int, probability: float): float =
  ## Probability of exactly `successes` successes in `trials` independent
  ## trials, each succeeding with `probability`.
  requireValidBinomialParameters(trials, probability)
  if successes < 0 or successes > trials:
    return 0.0
  # Handle the edges separately to avoid evaluating 0 * ln(0).
  if probability == 0.0:
    return (if successes == 0: 1.0 else: 0.0)
  if probability == 1.0:
    return (if successes == trials: 1.0 else: 0.0)
  let successCount = float(successes)
  let trialCount = float(trials)
  let logBinomialCoefficient =
    lgamma(trialCount + 1.0) - lgamma(successCount + 1.0) -
    lgamma(trialCount - successCount + 1.0)
  result = exp(
    logBinomialCoefficient + successCount * ln(probability) +
      (trialCount - successCount) * ln(1.0 - probability)
  )

proc binomialCdf*(successes, trials: int, probability: float): float =
  ## Probability of at most `successes` successes in `trials` trials.
  requireValidBinomialParameters(trials, probability)
  if successes < 0:
    return 0.0
  if successes >= trials:
    return 1.0
  # Standard identity linking the binomial cdf to the incomplete beta function.
  result = regularizedIncompleteBeta(
    float(trials - successes), float(successes + 1), 1.0 - probability, probability
  )

proc binomialSurvival*(successes, trials: int, probability: float): float =
  ## Probability of more than `successes` successes in `trials` trials.
  requireValidBinomialParameters(trials, probability)
  if successes < 0:
    return 1.0
  if successes >= trials:
    return 0.0
  result = regularizedIncompleteBeta(
    float(successes + 1), float(trials - successes), probability, 1.0 - probability
  )

# ---------------------------------------------------------------------------
# Poisson distribution
# ---------------------------------------------------------------------------

proc requireValidPoissonRate(rate: float) =
  if rate.isNaN or rate < 0.0:
    raise newException(ValueError, "rate must not be negative, got " & $rate)

proc poissonPmf*(count: int, rate: float): float =
  ## Probability of exactly `count` events when `rate` events are expected.
  requireValidPoissonRate(rate)
  if count < 0:
    return 0.0
  if rate == 0.0:
    return (if count == 0: 1.0 else: 0.0)
  let eventCount = float(count)
  result = exp(eventCount * ln(rate) - rate - lgamma(eventCount + 1.0))

proc poissonCdf*(count: int, rate: float): float =
  ## Probability of at most `count` events when `rate` events are expected.
  requireValidPoissonRate(rate)
  if count < 0:
    return 0.0
  if rate == 0.0:
    return 1.0
  # Standard identity linking the Poisson cdf to the incomplete gamma function.
  result = regularizedUpperIncompleteGamma(float(count + 1), rate)

proc poissonSurvival*(count: int, rate: float): float =
  ## Probability of more than `count` events when `rate` events are expected.
  requireValidPoissonRate(rate)
  if count < 0:
    return 1.0
  if rate == 0.0:
    return 0.0
  result = regularizedLowerIncompleteGamma(float(count + 1), rate)

# ---------------------------------------------------------------------------
# Negative binomial distribution
# ---------------------------------------------------------------------------

proc requireValidNegativeBinomialParameters(successes, probability: float) =
  requirePositive(successes, "successes")
  requireProbability(probability)
  if probability == 0.0:
    raise newException(ValueError, "probability must be greater than 0")

proc negativeBinomialPmf*(failures: int, successes, probability: float): float =
  ## Probability of exactly `failures` failures before the `successes`-th
  ## success, in independent trials that each succeed with `probability`.
  ## Matches `scipy.stats.nbinom(successes, probability).pmf(failures)`.
  ## Like scipy, `successes` need not be a whole number.
  requireValidNegativeBinomialParameters(successes, probability)
  if failures < 0:
    return 0.0
  # Handle this edge separately to avoid evaluating 0 * ln(0).
  if probability == 1.0:
    return (if failures == 0: 1.0 else: 0.0)
  let failureCount = float(failures)
  let logBinomialCoefficient =
    lgamma(failureCount + successes) - lgamma(successes) - lgamma(failureCount + 1.0)
  result = exp(
    logBinomialCoefficient + successes * ln(probability) +
      failureCount * log1p(-probability)
  )

proc negativeBinomialCdf*(failures: int, successes, probability: float): float =
  ## Probability of at most `failures` failures before the `successes`-th
  ## success. Matches `scipy.stats.nbinom(successes, probability).cdf`.
  requireValidNegativeBinomialParameters(successes, probability)
  if failures < 0:
    return 0.0
  # Standard identity linking the negative binomial cdf to the incomplete
  # beta function.
  result = regularizedIncompleteBeta(
    successes, float(failures + 1), probability, 1.0 - probability
  )

proc negativeBinomialSurvival*(failures: int, successes, probability: float): float =
  ## Probability of more than `failures` failures before the `successes`-th
  ## success. Matches `scipy.stats.nbinom(successes, probability).sf`.
  requireValidNegativeBinomialParameters(successes, probability)
  if failures < 0:
    return 1.0
  # Uses the symmetry I_x(a, b) = 1 - I_(1-x)(b, a) rather than 1 - cdf.
  result = regularizedIncompleteBeta(
    float(failures + 1), successes, 1.0 - probability, probability
  )

# ---------------------------------------------------------------------------
# Geometric distribution
# ---------------------------------------------------------------------------

proc requireValidGeometricProbability(probability: float) =
  requireProbability(probability)
  if probability == 0.0:
    raise newException(ValueError, "probability must be greater than 0")

proc geometricPmf*(trials: int, probability: float): float =
  ## Probability that the first success happens on trial number `trials`
  ## (counting from 1), when each trial succeeds with `probability`.
  ## Matches `scipy.stats.geom(probability).pmf(trials)`.
  requireValidGeometricProbability(probability)
  if trials < 1:
    return 0.0
  # Handle this edge separately to avoid evaluating 0 * ln(0).
  if probability == 1.0:
    return (if trials == 1: 1.0 else: 0.0)
  result = probability * exp(float(trials - 1) * log1p(-probability))

proc geometricCdf*(trials: int, probability: float): float =
  ## Probability that the first success happens on or before trial number
  ## `trials`. Matches `scipy.stats.geom(probability).cdf(trials)`.
  requireValidGeometricProbability(probability)
  if trials < 1:
    return 0.0
  if probability == 1.0:
    return 1.0
  result = -expm1(float(trials) * log1p(-probability))

proc geometricSurvival*(trials: int, probability: float): float =
  ## Probability that the first success happens after trial number
  ## `trials`. Matches `scipy.stats.geom(probability).sf(trials)`.
  requireValidGeometricProbability(probability)
  if trials < 1:
    return 1.0
  if probability == 1.0:
    return 0.0
  result = exp(float(trials) * log1p(-probability))

# ---------------------------------------------------------------------------
# Hypergeometric distribution
# ---------------------------------------------------------------------------

proc requireValidHypergeometricParameters(populationSize, successStates, draws: int) =
  if populationSize < 0:
    raise newException(ValueError, "populationSize must not be negative")
  if successStates < 0 or successStates > populationSize:
    raise newException(ValueError, "successStates must be between 0 and populationSize")
  if draws < 0 or draws > populationSize:
    raise newException(ValueError, "draws must be between 0 and populationSize")

proc logBinomialCoefficient(total, chosen: int): float =
  ## Returns ln(total choose chosen), for 0 <= chosen <= total. Written as
  ## -ln(total + 1) - logBeta(total - chosen + 1, chosen + 1): `logBeta`
  ## combines the lgamma terms without the cancellation error that summing
  ## three large lgamma values would have.
  result = -ln(float(total + 1)) - logBeta(float(total - chosen + 1), float(chosen + 1))

proc hypergeometricPmfInSupport(
    successesDrawn, populationSize, successStates, draws: int
): float =
  ## The pmf, for parameters already checked and `successesDrawn` known to be
  ## possible.
  let failureStates = populationSize - successStates
  result = exp(
    logBinomialCoefficient(successStates, successesDrawn) +
      logBinomialCoefficient(failureStates, draws - successesDrawn) -
      logBinomialCoefficient(populationSize, draws)
  )

proc hypergeometricSumOfPmf(
    first, last, populationSize, successStates, draws: int
): float =
  ## Sum of the pmf from `first` to `last` successes drawn, inclusive.
  result = 0.0
  for successesDrawn in first .. last:
    result +=
      hypergeometricPmfInSupport(successesDrawn, populationSize, successStates, draws)

proc hypergeometricPmf*(
    successesDrawn, populationSize, successStates, draws: int
): float =
  ## Probability of drawing exactly `successesDrawn` successes when `draws`
  ## items are drawn without replacement from `populationSize` items, of
  ## which `successStates` count as successes.
  ##
  ## Matches `scipy.stats.hypergeom(M, n, N).pmf(k)` with
  ## `M = populationSize`, `n = successStates`, `N = draws` and
  ## `k = successesDrawn`.
  requireValidHypergeometricParameters(populationSize, successStates, draws)
  let fewestPossible = max(0, draws - (populationSize - successStates))
  let mostPossible = min(successStates, draws)
  if successesDrawn < fewestPossible or successesDrawn > mostPossible:
    return 0.0
  result =
    hypergeometricPmfInSupport(successesDrawn, populationSize, successStates, draws)

proc hypergeometricCdf*(
    successesDrawn, populationSize, successStates, draws: int
): float =
  ## Probability of drawing at most `successesDrawn` successes. Matches
  ## `scipy.stats.hypergeom(M, n, N).cdf(k)`; see `hypergeometricPmf` for
  ## the parameter names.
  requireValidHypergeometricParameters(populationSize, successStates, draws)
  let fewestPossible = max(0, draws - (populationSize - successStates))
  let mostPossible = min(successStates, draws)
  if successesDrawn < fewestPossible:
    return 0.0
  if successesDrawn >= mostPossible:
    return 1.0
  # Sum the pmf over the tail on the far side of the mean from
  # `successesDrawn`, which is the smaller of the two sums. Summing the
  # larger one and subtracting from 1 would lose a tiny result entirely.
  let mean = float(draws) * float(successStates) / float(populationSize)
  if float(successesDrawn) < mean:
    result = hypergeometricSumOfPmf(
      fewestPossible, successesDrawn, populationSize, successStates, draws
    )
  else:
    result =
      1.0 -
      hypergeometricSumOfPmf(
        successesDrawn + 1, mostPossible, populationSize, successStates, draws
      )

proc hypergeometricSurvival*(
    successesDrawn, populationSize, successStates, draws: int
): float =
  ## Probability of drawing more than `successesDrawn` successes. Matches
  ## `scipy.stats.hypergeom(M, n, N).sf(k)`; see `hypergeometricPmf` for the
  ## parameter names.
  requireValidHypergeometricParameters(populationSize, successStates, draws)
  let fewestPossible = max(0, draws - (populationSize - successStates))
  let mostPossible = min(successStates, draws)
  if successesDrawn < fewestPossible:
    return 1.0
  if successesDrawn >= mostPossible:
    return 0.0
  # As in hypergeometricCdf, sum whichever tail is smaller.
  let mean = float(draws) * float(successStates) / float(populationSize)
  if float(successesDrawn) < mean:
    result =
      1.0 -
      hypergeometricSumOfPmf(
        fewestPossible, successesDrawn, populationSize, successStates, draws
      )
  else:
    result = hypergeometricSumOfPmf(
      successesDrawn + 1, mostPossible, populationSize, successStates, draws
    )

# ---------------------------------------------------------------------------
# Array versions: apply the scalar proc to every element of a num array.
# ---------------------------------------------------------------------------

proc normalPdf*[T: SomeNumber](
    values: NDArray[T], mean = 0.0, standardDeviation = 1.0
): NDArray[float] =
  values.mapIt(normalPdf(float(it), mean, standardDeviation))

proc normalCdf*[T: SomeNumber](
    values: NDArray[T], mean = 0.0, standardDeviation = 1.0
): NDArray[float] =
  values.mapIt(normalCdf(float(it), mean, standardDeviation))

proc normalSurvival*[T: SomeNumber](
    values: NDArray[T], mean = 0.0, standardDeviation = 1.0
): NDArray[float] =
  values.mapIt(normalSurvival(float(it), mean, standardDeviation))

proc normalQuantile*(
    probabilities: NDArray[float], mean = 0.0, standardDeviation = 1.0
): NDArray[float] =
  probabilities.mapIt(normalQuantile(it, mean, standardDeviation))

proc studentTPdf*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  # The normaliser is computed once here; each element still checks the
  # parameter, so invalid parameters raise exactly as the scalar proc does.
  let logNormaliser = studentTLogNormaliser(degreesOfFreedom)
  values.mapIt(
    studentTPdfGivenLogNormaliser(float(it), degreesOfFreedom, logNormaliser)
  )

proc studentTCdf*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  values.mapIt(studentTCdf(float(it), degreesOfFreedom))

proc studentTSurvival*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  values.mapIt(studentTSurvival(float(it), degreesOfFreedom))

proc studentTQuantile*(
    probabilities: NDArray[float], degreesOfFreedom: float
): NDArray[float] =
  probabilities.mapIt(studentTQuantile(it, degreesOfFreedom))

proc chiSquaredPdf*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  let logNormaliser = chiSquaredLogNormaliser(degreesOfFreedom)
  values.mapIt(
    chiSquaredPdfGivenLogNormaliser(float(it), degreesOfFreedom, logNormaliser)
  )

proc chiSquaredCdf*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  values.mapIt(chiSquaredCdf(float(it), degreesOfFreedom))

proc chiSquaredSurvival*[T: SomeNumber](
    values: NDArray[T], degreesOfFreedom: float
): NDArray[float] =
  values.mapIt(chiSquaredSurvival(float(it), degreesOfFreedom))

proc chiSquaredQuantile*(
    probabilities: NDArray[float], degreesOfFreedom: float
): NDArray[float] =
  probabilities.mapIt(chiSquaredQuantile(it, degreesOfFreedom))

proc fPdf*[T: SomeNumber](
    values: NDArray[T], numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): NDArray[float] =
  let logNormaliser =
    fLogNormaliser(numeratorDegreesOfFreedom, denominatorDegreesOfFreedom)
  values.mapIt(
    fPdfGivenLogNormaliser(
      float(it), numeratorDegreesOfFreedom, denominatorDegreesOfFreedom, logNormaliser
    )
  )

proc fCdf*[T: SomeNumber](
    values: NDArray[T], numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): NDArray[float] =
  values.mapIt(fCdf(float(it), numeratorDegreesOfFreedom, denominatorDegreesOfFreedom))

proc fSurvival*[T: SomeNumber](
    values: NDArray[T], numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
): NDArray[float] =
  values.mapIt(
    fSurvival(float(it), numeratorDegreesOfFreedom, denominatorDegreesOfFreedom)
  )

proc fQuantile*(
    probabilities: NDArray[float],
    numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float,
): NDArray[float] =
  probabilities.mapIt(
    fQuantile(it, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom)
  )

proc gammaPdf*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(gammaPdf(float(it), shape, scale))

proc gammaCdf*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(gammaCdf(float(it), shape, scale))

proc gammaSurvival*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(gammaSurvival(float(it), shape, scale))

proc gammaQuantile*(
    probabilities: NDArray[float], shape: float, scale = 1.0
): NDArray[float] =
  probabilities.mapIt(gammaQuantile(it, shape, scale))

proc betaPdf*[T: SomeNumber](
    values: NDArray[T], shapeA, shapeB: float
): NDArray[float] =
  values.mapIt(betaPdf(float(it), shapeA, shapeB))

proc betaCdf*[T: SomeNumber](
    values: NDArray[T], shapeA, shapeB: float
): NDArray[float] =
  values.mapIt(betaCdf(float(it), shapeA, shapeB))

proc betaSurvival*[T: SomeNumber](
    values: NDArray[T], shapeA, shapeB: float
): NDArray[float] =
  values.mapIt(betaSurvival(float(it), shapeA, shapeB))

proc betaQuantile*(
    probabilities: NDArray[float], shapeA, shapeB: float
): NDArray[float] =
  probabilities.mapIt(betaQuantile(it, shapeA, shapeB))

proc uniformPdf*[T: SomeNumber](
    values: NDArray[T], lower = 0.0, upper = 1.0
): NDArray[float] =
  values.mapIt(uniformPdf(float(it), lower, upper))

proc uniformCdf*[T: SomeNumber](
    values: NDArray[T], lower = 0.0, upper = 1.0
): NDArray[float] =
  values.mapIt(uniformCdf(float(it), lower, upper))

proc uniformSurvival*[T: SomeNumber](
    values: NDArray[T], lower = 0.0, upper = 1.0
): NDArray[float] =
  values.mapIt(uniformSurvival(float(it), lower, upper))

proc uniformQuantile*(
    probabilities: NDArray[float], lower = 0.0, upper = 1.0
): NDArray[float] =
  probabilities.mapIt(uniformQuantile(it, lower, upper))

proc exponentialPdf*[T: SomeNumber](values: NDArray[T], rate = 1.0): NDArray[float] =
  values.mapIt(exponentialPdf(float(it), rate))

proc exponentialCdf*[T: SomeNumber](values: NDArray[T], rate = 1.0): NDArray[float] =
  values.mapIt(exponentialCdf(float(it), rate))

proc exponentialSurvival*[T: SomeNumber](
    values: NDArray[T], rate = 1.0
): NDArray[float] =
  values.mapIt(exponentialSurvival(float(it), rate))

proc exponentialQuantile*(probabilities: NDArray[float], rate = 1.0): NDArray[float] =
  probabilities.mapIt(exponentialQuantile(it, rate))

proc binomialPmf*(
    successes: NDArray[int], trials: int, probability: float
): NDArray[float] =
  successes.mapIt(binomialPmf(it, trials, probability))

proc binomialCdf*(
    successes: NDArray[int], trials: int, probability: float
): NDArray[float] =
  successes.mapIt(binomialCdf(it, trials, probability))

proc binomialSurvival*(
    successes: NDArray[int], trials: int, probability: float
): NDArray[float] =
  successes.mapIt(binomialSurvival(it, trials, probability))

proc poissonPmf*(counts: NDArray[int], rate: float): NDArray[float] =
  counts.mapIt(poissonPmf(it, rate))

proc poissonCdf*(counts: NDArray[int], rate: float): NDArray[float] =
  counts.mapIt(poissonCdf(it, rate))

proc poissonSurvival*(counts: NDArray[int], rate: float): NDArray[float] =
  counts.mapIt(poissonSurvival(it, rate))

proc logNormalPdf*[T: SomeNumber](
    values: NDArray[T], logStandardDeviation: float, scale = 1.0
): NDArray[float] =
  values.mapIt(logNormalPdf(float(it), logStandardDeviation, scale))

proc logNormalCdf*[T: SomeNumber](
    values: NDArray[T], logStandardDeviation: float, scale = 1.0
): NDArray[float] =
  values.mapIt(logNormalCdf(float(it), logStandardDeviation, scale))

proc logNormalSurvival*[T: SomeNumber](
    values: NDArray[T], logStandardDeviation: float, scale = 1.0
): NDArray[float] =
  values.mapIt(logNormalSurvival(float(it), logStandardDeviation, scale))

proc logNormalQuantile*(
    probabilities: NDArray[float], logStandardDeviation: float, scale = 1.0
): NDArray[float] =
  probabilities.mapIt(logNormalQuantile(it, logStandardDeviation, scale))

proc weibullPdf*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(weibullPdf(float(it), shape, scale))

proc weibullCdf*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(weibullCdf(float(it), shape, scale))

proc weibullSurvival*[T: SomeNumber](
    values: NDArray[T], shape: float, scale = 1.0
): NDArray[float] =
  values.mapIt(weibullSurvival(float(it), shape, scale))

proc weibullQuantile*(
    probabilities: NDArray[float], shape: float, scale = 1.0
): NDArray[float] =
  probabilities.mapIt(weibullQuantile(it, shape, scale))

proc cauchyPdf*[T: SomeNumber](
    values: NDArray[T], location = 0.0, scale = 1.0
): NDArray[float] =
  values.mapIt(cauchyPdf(float(it), location, scale))

proc cauchyCdf*[T: SomeNumber](
    values: NDArray[T], location = 0.0, scale = 1.0
): NDArray[float] =
  values.mapIt(cauchyCdf(float(it), location, scale))

proc cauchySurvival*[T: SomeNumber](
    values: NDArray[T], location = 0.0, scale = 1.0
): NDArray[float] =
  values.mapIt(cauchySurvival(float(it), location, scale))

proc cauchyQuantile*(
    probabilities: NDArray[float], location = 0.0, scale = 1.0
): NDArray[float] =
  probabilities.mapIt(cauchyQuantile(it, location, scale))

proc negativeBinomialPmf*(
    failures: NDArray[int], successes, probability: float
): NDArray[float] =
  failures.mapIt(negativeBinomialPmf(it, successes, probability))

proc negativeBinomialCdf*(
    failures: NDArray[int], successes, probability: float
): NDArray[float] =
  failures.mapIt(negativeBinomialCdf(it, successes, probability))

proc negativeBinomialSurvival*(
    failures: NDArray[int], successes, probability: float
): NDArray[float] =
  failures.mapIt(negativeBinomialSurvival(it, successes, probability))

proc geometricPmf*(trials: NDArray[int], probability: float): NDArray[float] =
  trials.mapIt(geometricPmf(it, probability))

proc geometricCdf*(trials: NDArray[int], probability: float): NDArray[float] =
  trials.mapIt(geometricCdf(it, probability))

proc geometricSurvival*(trials: NDArray[int], probability: float): NDArray[float] =
  trials.mapIt(geometricSurvival(it, probability))

proc hypergeometricPmf*(
    successesDrawn: NDArray[int], populationSize, successStates, draws: int
): NDArray[float] =
  successesDrawn.mapIt(hypergeometricPmf(it, populationSize, successStates, draws))

proc hypergeometricCdf*(
    successesDrawn: NDArray[int], populationSize, successStates, draws: int
): NDArray[float] =
  successesDrawn.mapIt(hypergeometricCdf(it, populationSize, successStates, draws))

proc hypergeometricSurvival*(
    successesDrawn: NDArray[int], populationSize, successStates, draws: int
): NDArray[float] =
  successesDrawn.mapIt(hypergeometricSurvival(it, populationSize, successStates, draws))
