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
