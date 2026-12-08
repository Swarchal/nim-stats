## Input checks shared by the nimstats modules. Used internally; not
## re-exported from `nimstats`.

import num

proc requireAtLeast*[T](values: NDArray[T], minimumSize: int, procName: string) =
  ## Raises a `ValueError` naming `procName` if `values` has fewer than
  ## `minimumSize` elements.
  if values.size == 0 and minimumSize > 0:
    raise newException(ValueError, procName & " of an empty array")
  if values.size < minimumSize:
    raise newException(
      ValueError, procName & " requires at least " & $minimumSize & " values"
    )

proc requirePairedValues*[T](x, y: NDArray[T], minimumSize: int, procName: string) =
  ## Raises a `ValueError` naming `procName` unless `x` and `y` have the same
  ## size and at least `minimumSize` pairs.
  if x.size != y.size:
    raise newException(ValueError, procName & " requires x and y of the same size")
  if x.size < minimumSize:
    raise newException(
      ValueError, procName & " requires at least " & $minimumSize & " pairs of values"
    )

proc covarianceCholeskyFactor*(
    mean, covariance: NDArray[float], procName: string
): NDArray[float] =
  ## Checks that `covariance` is a symmetric positive-definite d x d matrix
  ## for a 1-d `mean` of length d, raising a `ValueError` naming `procName`
  ## if not, and returns its lower-triangular Cholesky factor.
  if mean.ndim != 1:
    raise newException(ValueError, procName & " requires a 1-d mean")
  let dimension = mean.size
  if covariance.ndim != 2 or covariance.shape[0] != dimension or
      covariance.shape[1] != dimension:
    raise newException(
      ValueError,
      procName & " requires a " & $dimension & " x " & $dimension &
        " covariance to match the mean",
    )
  for row in 0 ..< dimension:
    for column in 0 ..< row:
      let above = covariance[column, row]
      let below = covariance[row, column]
      if abs(above - below) > 1e-10 * max(abs(above), abs(below)):
        raise newException(ValueError, procName & " requires a symmetric covariance")
  try:
    result = cholesky(covariance)
  except ValueError:
    raise
      newException(ValueError, procName & " requires a positive-definite covariance")
