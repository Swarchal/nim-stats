## Special functions needed by the probability distributions.
##
## `std/math` already provides `gamma`, `lgamma`, `erf` and `erfc`. This
## module adds the regularized incomplete gamma and beta functions, which the
## cdfs of the chi-squared, Student's t, F, binomial and Poisson
## distributions are built on.
##
## The algorithms follow "Numerical Recipes" (Press et al.), using a series
## expansion or a continued fraction depending on which converges faster.
## The number of iterations needed grows with the square root of the shape
## parameters. If a calculation has not converged after `maximumIterations`
## (around shape parameters of 1e8 and above, depending on the limit), a
## `ValueError` is raised rather than returning an inaccurate value.

import std/math

const
  maximumIterations = 100_000
  # Above this, lgamma is expanded with Stirling's series (see below).
  stirlingThreshold = 20.0
  relativeTolerance = 1.0e-15
  # Stand-in for zero, so continued fractions never divide by zero.
  tinyNumber = 1.0e-300

proc avoidZero(value: float): float =
  if abs(value) < tinyNumber:
    result = tinyNumber
  else:
    result = value

proc raiseNotConverged(functionName: string) =
  raise newException(
    ValueError, functionName & " did not converge: the shape parameters are too large"
  )

proc lnOnePlus(value: float): float =
  ## Returns ln(1 + value), accurate even when `value` is tiny, where
  ## computing 1 + value first would round away most of its digits.
  let onePlusValue = 1.0 + value
  if onePlusValue == 1.0:
    return value
  # Corrects for the rounding in onePlusValue (Goldberg, 1991).
  result = ln(onePlusValue) * value / (onePlusValue - 1.0)

proc stirlingCorrection(value: float): float =
  ## The remainder of Stirling's series for lgamma:
  ## lgamma(x) = (x - 0.5) ln(x) - x + 0.5 ln(2 pi) + stirlingCorrection(x).
  ## Accurate to about 1e-17 for x >= stirlingThreshold.
  let reciprocal = 1.0 / value
  let reciprocalSquared = reciprocal * reciprocal
  result =
    reciprocal * (
      1.0 / 12.0 -
      reciprocalSquared * (
        1.0 / 360.0 -
        reciprocalSquared *
        (1.0 / 1260.0 - reciprocalSquared * (1.0 / 1680.0 - reciprocalSquared / 1188.0))
      )
    )

proc gammaLogPrefactor(shape, integrationLimit: float): float =
  ## Returns -x + a ln(x) - lgamma(a), the logarithm of the factor shared by
  ## the series and the continued fraction. For a large shape, the three
  ## terms are huge and nearly cancel, so the Stirling expansion is used to
  ## cancel them exactly before any rounding happens.
  if shape < stirlingThreshold:
    return -integrationLimit + shape * ln(integrationLimit) - lgamma(shape)
  let relativeDistance = (integrationLimit - shape) / shape
  result =
    shape * (lnOnePlus(relativeDistance) - relativeDistance) + 0.5 * ln(shape) -
    0.5 * ln(2.0 * PI) - stirlingCorrection(shape)

proc lowerGammaSeries(shape, integrationLimit: float): float =
  ## Series expansion of the regularized lower incomplete gamma function.
  ## Converges quickly when integrationLimit < shape + 1.
  var term = 1.0 / shape
  var total = term
  var denominator = shape
  for _ in 1 .. maximumIterations:
    denominator += 1.0
    term *= integrationLimit / denominator
    total += term
    if abs(term) < abs(total) * relativeTolerance:
      return total * exp(gammaLogPrefactor(shape, integrationLimit))
  raiseNotConverged("incomplete gamma series")

proc upperGammaContinuedFraction(shape, integrationLimit: float): float =
  ## Continued fraction for the regularized upper incomplete gamma function,
  ## evaluated with the modified Lentz method. Converges quickly when
  ## integrationLimit >= shape + 1.
  var denominatorTerm = integrationLimit + 1.0 - shape
  var lentzC = 1.0 / tinyNumber
  var lentzD = 1.0 / denominatorTerm
  var fraction = lentzD
  for iteration in 1 .. maximumIterations:
    let step = float(iteration)
    let numeratorTerm = -step * (step - shape)
    denominatorTerm += 2.0
    lentzD = 1.0 / avoidZero(numeratorTerm * lentzD + denominatorTerm)
    lentzC = avoidZero(denominatorTerm + numeratorTerm / lentzC)
    let change = lentzD * lentzC
    fraction *= change
    if abs(change - 1.0) < relativeTolerance:
      return fraction * exp(gammaLogPrefactor(shape, integrationLimit))
  raiseNotConverged("incomplete gamma continued fraction")

proc regularizedLowerIncompleteGamma*(shape, integrationLimit: float): float =
  ## Returns P(shape, integrationLimit), the regularized lower incomplete
  ## gamma function. This is the cdf of a gamma distribution with the given
  ## shape and scale 1.
  if shape <= 0.0:
    raise newException(ValueError, "shape must be positive")
  if integrationLimit.isNaN:
    return NaN
  if integrationLimit <= 0.0:
    return 0.0
  if integrationLimit == Inf:
    return 1.0
  if integrationLimit < shape + 1.0:
    result = lowerGammaSeries(shape, integrationLimit)
  else:
    result = 1.0 - upperGammaContinuedFraction(shape, integrationLimit)

proc regularizedUpperIncompleteGamma*(shape, integrationLimit: float): float =
  ## Returns Q(shape, integrationLimit) = 1 - P(shape, integrationLimit),
  ## the regularized upper incomplete gamma function.
  if shape <= 0.0:
    raise newException(ValueError, "shape must be positive")
  if integrationLimit.isNaN:
    return NaN
  if integrationLimit <= 0.0:
    return 1.0
  if integrationLimit == Inf:
    return 0.0
  if integrationLimit < shape + 1.0:
    result = 1.0 - lowerGammaSeries(shape, integrationLimit)
  else:
    result = upperGammaContinuedFraction(shape, integrationLimit)

proc betaContinuedFraction(
    shapeA, shapeB, integrationLimit, complementOfLimit: float
): float =
  ## Continued fraction for the incomplete beta function, evaluated with the
  ## modified Lentz method. Each iteration applies one "even" and one "odd"
  ## term of the fraction.
  var lentzC = 1.0
  # The first term is 1 - (a + b) x / (a + 1), rearranged so that it does
  # not subtract two nearly equal numbers when x is close to 1.
  let firstTerm =
    (1.0 - shapeB + (shapeA + shapeB) * complementOfLimit) / (shapeA + 1.0)
  var lentzD = 1.0 / avoidZero(firstTerm)
  var fraction = lentzD
  for iteration in 1 .. maximumIterations:
    let step = float(iteration)

    let evenTerm =
      step * (shapeB - step) * integrationLimit /
      ((shapeA + 2.0 * step - 1.0) * (shapeA + 2.0 * step))
    lentzD = 1.0 / avoidZero(1.0 + evenTerm * lentzD)
    lentzC = avoidZero(1.0 + evenTerm / lentzC)
    fraction *= lentzD * lentzC

    let oddTerm =
      -(shapeA + step) * (shapeA + shapeB + step) * integrationLimit /
      ((shapeA + 2.0 * step) * (shapeA + 2.0 * step + 1.0))
    lentzD = 1.0 / avoidZero(1.0 + oddTerm * lentzD)
    lentzC = avoidZero(1.0 + oddTerm / lentzC)
    let change = lentzD * lentzC
    fraction *= change
    if abs(change - 1.0) < relativeTolerance:
      return fraction
  raiseNotConverged("incomplete beta continued fraction")

proc logBeta*(shapeA, shapeB: float): float =
  ## Returns the natural logarithm of the beta function B(shapeA, shapeB).
  ##
  ## Computing lgamma(a) + lgamma(b) - lgamma(a + b) directly loses digits
  ## when a or b is large, since the terms are huge and nearly cancel. In
  ## that case lgamma is expanded with Stirling's series and the large terms
  ## are cancelled algebraically instead.
  let smaller = min(shapeA, shapeB)
  let larger = max(shapeA, shapeB)
  let total = shapeA + shapeB
  if larger < stirlingThreshold:
    result = lgamma(shapeA) + lgamma(shapeB) - lgamma(total)
  elif smaller < stirlingThreshold:
    # Only the larger shape is expanded; lgamma(smaller) is small and exact.
    result =
      lgamma(smaller) + (larger - 0.5) * lnOnePlus(-smaller / total) -
      smaller * ln(total) + smaller + stirlingCorrection(larger) -
      stirlingCorrection(total)
  else:
    result =
      0.5 * ln(2.0 * PI) - 0.5 * ln(total) + (shapeA - 0.5) * lnOnePlus(-shapeB / total) +
      (shapeB - 0.5) * lnOnePlus(-shapeA / total) + stirlingCorrection(shapeA) +
      stirlingCorrection(shapeB) - stirlingCorrection(total)

proc lnOfProbability(probability, complementOfProbability: float): float =
  ## Returns ln(probability), using whichever of the two inputs is more
  ## accurate: near 1, ln(1 - complement) keeps more digits.
  if probability > 0.5:
    result = lnOnePlus(-complementOfProbability)
  else:
    result = ln(probability)

proc regularizedIncompleteBeta*(
    shapeA, shapeB, integrationLimit, complementOfLimit: float
): float =
  ## Returns I_x(shapeA, shapeB) where x is `integrationLimit`, given
  ## `complementOfLimit` = 1 - x as well.
  ##
  ## Use this form when x is very close to 1 and 1 - x can be computed
  ## directly (for example as b / (a + b) rather than 1 - a / (a + b)):
  ## subtracting from 1 loses digits that this calculation needs.
  if shapeA <= 0.0 or shapeB <= 0.0:
    raise newException(ValueError, "shapeA and shapeB must be positive")
  # The boundaries are checked before NaN: an infinite input to a ratio like
  # a / (a + b) leaves one argument exactly 0 and the other Inf / Inf = NaN,
  # and the boundary then decides the result. A NaN input makes both
  # arguments NaN, so it still gives NaN.
  if integrationLimit <= 0.0:
    return 0.0
  if complementOfLimit <= 0.0:
    return 1.0
  if integrationLimit.isNaN or complementOfLimit.isNaN:
    return NaN
  let logPrefactor =
    shapeA * lnOfProbability(integrationLimit, complementOfLimit) +
    shapeB * lnOfProbability(complementOfLimit, integrationLimit) -
    logBeta(shapeA, shapeB)
  let prefactor = exp(logPrefactor)
  # The continued fraction converges fastest below this point; above it,
  # use the symmetry I_x(a, b) = 1 - I_(1-x)(b, a).
  if integrationLimit < (shapeA + 1.0) / (shapeA + shapeB + 2.0):
    result =
      prefactor *
      betaContinuedFraction(shapeA, shapeB, integrationLimit, complementOfLimit) / shapeA
  else:
    result =
      1.0 -
      prefactor *
      betaContinuedFraction(shapeB, shapeA, complementOfLimit, integrationLimit) / shapeB

proc regularizedIncompleteBeta*(shapeA, shapeB, integrationLimit: float): float =
  ## Returns I_x(shapeA, shapeB) where x is `integrationLimit`, the
  ## regularized incomplete beta function. This is the cdf of a beta
  ## distribution with the given shapes.
  result =
    regularizedIncompleteBeta(shapeA, shapeB, integrationLimit, 1.0 - integrationLimit)
