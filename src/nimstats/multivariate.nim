## The multivariate normal distribution.
##
## `points` is an n x d array with one point per row, or a 1-d array of
## length d for a single point (when d is 1, a 1-d array of n points); `mean` has length d and `covariance` is
## d x d, symmetric and positive-definite. The result has one value per
## point. Like `scipy.stats.multivariate_normal`.
##
## ```nim
## let mean = toNDArray(@[0.0, 0.0])
## let covariance = toNDArray(@[@[1.0, 0.5], @[0.5, 2.0]])
## echo multivariateNormalPdf(toNDArray(@[@[0.0, 0.0], @[1.0, -1.0]]), mean, covariance)
## ```
##
## Random draws are `multivariateNormalSample` in `nimstats/sampling`.
##
## A NaN in a point gives NaN for that point. Mismatched shapes, or a
## covariance that is not symmetric and positive-definite, raise a
## `ValueError`.

import std/math
import num
import ./validation

proc multivariateNormalLogPdf*(
    points, mean, covariance: NDArray[float]
): NDArray[float] =
  ## The log of the multivariate normal density at each point:
  ## -(d ln(2 pi) + ln det(covariance) + squared Mahalanobis distance) / 2.
  ## Matches `scipy.stats.multivariate_normal(mean, covariance).logpdf`.
  let lowerFactor =
    covarianceCholeskyFactor(mean, covariance, "multivariateNormalLogPdf")
  let dimension = mean.size
  var pointRows = points
  if points.ndim == 1 and dimension == 1:
    # As in scipy, a 1-d array holds one value per point when d is 1.
    pointRows = points.reshape(points.size, 1)
  elif points.ndim == 1:
    pointRows = points.reshape(1, points.size)
  if pointRows.ndim != 2 or pointRows.shape[1] != dimension:
    raise newException(
      ValueError,
      "multivariateNormalLogPdf requires points with " & $dimension &
        " values each, to match the mean",
    )

  # ln det(covariance) = 2 * sum of ln(diagonal of the Cholesky factor)
  var logDeterminant = 0.0
  for index in 0 ..< dimension:
    logDeterminant += 2.0 * ln(lowerFactor[index, index])

  # Each column of `deviations` is one point minus the mean; solving against
  # the covariance gives inverse(covariance) * deviation for every point.
  let deviations = (pointRows - mean.reshape(1, dimension)).transpose()
  let solved = choSolve(lowerFactor, deviations)
  let squaredDistances = sum(deviations * solved, axis = 0)
  result =
    (squaredDistances + (float(dimension) * ln(2.0 * PI) + logDeterminant)) * -0.5

proc multivariateNormalPdf*(points, mean, covariance: NDArray[float]): NDArray[float] =
  ## The multivariate normal density at each point. Matches
  ## `scipy.stats.multivariate_normal(mean, covariance).pdf`.
  result = exp(multivariateNormalLogPdf(points, mean, covariance))
