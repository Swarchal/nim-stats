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

proc studentTPdf*(value: float, degreesOfFreedom: float): float =
  requirePositive(degreesOfFreedom, "degreesOfFreedom")
  let logDensity =
    lgamma((degreesOfFreedom + 1.0) / 2.0) - lgamma(degreesOfFreedom / 2.0) -
    0.5 * ln(degreesOfFreedom * PI) -
    (degreesOfFreedom + 1.0) / 2.0 * ln(1.0 + value * value / degreesOfFreedom)
  result = exp(logDensity)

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

proc chiSquaredPdf*(value: float, degreesOfFreedom: float): float =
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
    (halfDegreesOfFreedom - 1.0) * ln(value) - value / 2.0 -
    halfDegreesOfFreedom * ln(2.0) - lgamma(halfDegreesOfFreedom)
  result = exp(logDensity)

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

proc fPdf*(
    value: float, numeratorDegreesOfFreedom, denominatorDegreesOfFreedom: float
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
    ) - ln(value) -
    logBeta(numeratorDegreesOfFreedom / 2.0, denominatorDegreesOfFreedom / 2.0)
  result = exp(logDensity)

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
  values.mapIt(studentTPdf(float(it), degreesOfFreedom))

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
  values.mapIt(chiSquaredPdf(float(it), degreesOfFreedom))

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
  values.mapIt(fPdf(float(it), numeratorDegreesOfFreedom, denominatorDegreesOfFreedom))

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
