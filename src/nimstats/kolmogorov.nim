## Null distributions of the Kolmogorov-Smirnov statistic for a sample of
## size n, used by `kolmogorovSmirnovTest`:
## - `kolmogorovSmirnovSurvival`: the two-sided statistic D, like
##   `scipy.stats.kstwo.sf`
## - `smirnovSurvival`: the one-sided statistic D+ (or D-), like
##   `scipy.stats.ksone.sf`
##
## Both are exact except for very large samples, where the two-sided
## survival function uses the Pelz-Good asymptotic series, as scipy does.

import std/math
import num

proc smirnovSurvival*(statistic: float, sampleSize: int): float =
  ## Probability that the one-sided statistic D+ of a sample of `sampleSize`
  ## values is at least `statistic`, from the exact Birnbaum-Tingey sum.
  ## Every term is positive, so even tiny probabilities keep their precision.
  if sampleSize < 1:
    raise newException(ValueError, "sampleSize must be at least 1")
  if statistic.isNaN:
    return NaN
  if statistic <= 0.0:
    return 1.0
  if statistic >= 1.0:
    return 0.0
  let size = float(sampleSize)
  let lastTerm = int(floor(size * (1.0 - statistic)))
  # Sum in log space relative to the largest term, which avoids underflow
  # when every term is tiny.
  var logTerms: seq[float]
  for termIndex in 0 .. lastTerm:
    let index = float(termIndex)
    let remainingGap = (size * (1.0 - statistic) - index) / size
    if remainingGap <= 0.0:
      continue
    let logBinomial =
      lgamma(size + 1.0) - lgamma(index + 1.0) - lgamma(size - index + 1.0)
    logTerms.add(
      logBinomial + (size - index) * ln(remainingGap) +
        (index - 1.0) * ln(statistic + index / size)
    )
  if logTerms.len == 0:
    return 0.0
  let largestLogTerm = max(logTerms)
  var scaledSum = 0.0
  for logTerm in logTerms:
    scaledSum += exp(logTerm - largestLogTerm)
  result = clamp(statistic * scaledSum * exp(largestLogTerm), 0.0, 1.0)

proc durbinMatrixCdf(sampleSize: int, statistic: float): float =
  ## The exact cdf of the two-sided statistic from the n-th power of a small
  ## matrix (Marsaglia, Tsang and Wang 2003, after Durbin). The matrix
  ## entries grow quickly, so powers are rescaled by 2^128 as they go and
  ## the scaling is undone at the end.
  const scaleExponent = 128
  let scaleFactor = pow(2.0, float(scaleExponent))
  let size = float(sampleSize)
  let scaledStatistic = size * statistic
  let bandIndex = int(ceil(scaledStatistic))
  let fractionalGap = float(bandIndex) - scaledStatistic
  let matrixSize = 2 * bandIndex - 1

  # Build the matrix H. Entry (row, column) is 1/(row - column + 1)! below
  # the band, with corrections in the first column and the last row.
  var inverseFactorials = newSeq[float](matrixSize)
  var firstColumn = newSeq[float](matrixSize)
  var factorialInverse = 1.0
  for index in 1 .. matrixSize:
    inverseFactorials[index - 1] = factorialInverse
    factorialInverse /= float(index)
    firstColumn[index - 1] = (1.0 - pow(fractionalGap, float(index))) * factorialInverse
  let cornerCorrection =
    pow(max(2.0 * fractionalGap - 1.0, 0.0), float(matrixSize)) -
    2.0 * pow(fractionalGap, float(matrixSize))
  firstColumn[matrixSize - 1] = (1.0 + cornerCorrection) * factorialInverse
  var matrix = zeros[float](matrixSize, matrixSize)
  for column in 1 ..< matrixSize:
    for row in column - 1 ..< matrixSize:
      matrix[row, column] = inverseFactorials[row - column + 1]
  for row in 0 ..< matrixSize:
    matrix[row, 0] = firstColumn[row]
  for column in 0 ..< matrixSize:
    matrix[matrixSize - 1, column] = firstColumn[matrixSize - 1 - column]

  # Raise H to the power n by repeated squaring.
  var matrixPower = eye[float](matrixSize)
  var resultExponent = 0
  var matrixExponent = 0
  var remainingPower = sampleSize
  while remainingPower > 0:
    if remainingPower mod 2 == 1:
      matrixPower = matmul(matrixPower, matrix)
      resultExponent += matrixExponent
    matrix = matmul(matrix, matrix)
    matrixExponent *= 2
    if abs(matrix[bandIndex - 1, bandIndex - 1]) > scaleFactor:
      matrix = matrix / scaleFactor
      matrixExponent += scaleExponent
    remainingPower = remainingPower div 2

  # The cdf is n!/n^n times the middle entry of H^n.
  result = matrixPower[bandIndex - 1, bandIndex - 1]
  for index in 1 .. sampleSize:
    result = float(index) * result / size
    if abs(result) < 1.0 / scaleFactor:
      result *= scaleFactor
      resultExponent -= scaleExponent
  if resultExponent != 0:
    result = result * pow(2.0, float(resultExponent))

proc pelzGoodCdf(sampleSize: int, statistic: float): float =
  ## The Pelz-Good asymptotic series for the cdf of the two-sided statistic,
  ## accurate for large samples.
  let rootN = sqrt(float(sampleSize))
  let z = rootN * statistic
  let zSquared = z * z
  let zFourth = zSquared * zSquared
  let zSixth = zFourth * zSquared
  let piSquared = PI * PI
  let piFourth = piSquared * piSquared
  let piSixth = piFourth * piSquared
  let logQ = -piSquared / 8.0 / zSquared
  if logQ < ln(2.2250738585072014e-308):
    return 0.0
  let q = exp(logQ)
  let k1a = -zSquared
  let k1b = piSquared / 4.0
  let k2a = 6.0 * zSixth + 2.0 * zFourth
  let k2b = (2.0 * zFourth - 5.0 * zSquared) * piSquared / 4.0
  let k2c = piFourth * (1.0 - 2.0 * zSquared) / 16.0
  let k3d = piSixth * (5.0 - 30.0 * zSquared) / 64.0
  let k3c = piFourth * (-60.0 * zSquared + 212.0 * zFourth) / 16.0
  let k3b = piSquared * (135.0 * zFourth - 96.0 * zSixth) / 4.0
  let k3a = -30.0 * zSixth - 90.0 * zFourth * zFourth
  var terms = [0.0, 0.0, 0.0, 0.0]
  let termCount = int(ceil(16.0 * z / PI))
  for termIndex in countdown(termCount, 1):
    let oddNumber = float(2 * termIndex - 1)
    let oddSquared = oddNumber * oddNumber
    let oddFourth = oddSquared * oddSquared
    let oddSixth = oddFourth * oddSquared
    let qPower = pow(q, 8.0 * float(termIndex))
    let coefficients = [
      1.0,
      k1a + k1b * oddSquared,
      k2a + k2b * oddSquared + k2c * oddFourth,
      k3a + k3b * oddSquared + k3c * oddFourth + k3d * oddSixth,
    ]
    for index in 0 .. 3:
      terms[index] = terms[index] * qPower + coefficients[index]
  let rootTwoPi = sqrt(2.0 * PI)
  let divisors = [z, 6.0 * zFourth, 72.0 * zSixth * z, 6480.0 * zFourth * zSixth]
  for index in 0 .. 3:
    terms[index] = terms[index] * q * rootTwoPi / divisors[index]

  let secondQ = exp(-piSquared / 2.0 / zSquared)
  var secondExtra = 0.0
  var thirdExtra = 0.0
  let rootThreeZ = sqrt(3.0) * z
  for termIndex in countdown(termCount, 1):
    let indexSquared = float(termIndex * termIndex)
    let qPower = pow(secondQ, indexSquared)
    let indexPi = PI * float(termIndex)
    secondExtra += indexSquared * qPower
    thirdExtra += (rootThreeZ + indexPi) * (rootThreeZ - indexPi) * indexSquared * qPower
  terms[2] += secondExtra * piSquared * rootTwoPi / (-36.0 * zSquared * z)
  terms[3] += thirdExtra * piSquared * rootTwoPi / (216.0 * zSixth)
  for index in 0 .. 3:
    result += terms[index] / pow(rootN, float(index))

proc kolmogorovSmirnovSurvival*(statistic: float, sampleSize: int): float =
  ## Probability that the two-sided statistic D of a sample of `sampleSize`
  ## values is at least `statistic`. Chooses between exact methods and the
  ## Pelz-Good approximation the same way as `scipy.stats.kstwo.sf`.
  if sampleSize < 1:
    raise newException(ValueError, "sampleSize must be at least 1")
  if statistic.isNaN:
    return NaN
  if statistic >= 1.0:
    return 0.0
  if statistic <= 0.0:
    return 1.0
  let size = float(sampleSize)
  let scaledStatistic = size * statistic
  if scaledStatistic <= 1.0:
    # Ruben and Gambino's exact formula for small statistics.
    if scaledStatistic <= 0.5:
      return 1.0
    let logCdf =
      lgamma(size + 1.0) - size * ln(size) + size * ln(2.0 * scaledStatistic - 1.0)
    return clamp(1.0 - exp(logCdf), 0.0, 1.0)
  if scaledStatistic >= size - 1.0:
    return clamp(2.0 * pow(1.0 - statistic, size), 0.0, 1.0)
  if statistic >= 0.5:
    # Both one-sided tails cannot be exceeded at once, so this is exact.
    return clamp(2.0 * smirnovSurvival(statistic, sampleSize), 0.0, 1.0)
  let scaledSquare = scaledStatistic * statistic
  if sampleSize <= 140:
    if scaledSquare <= 4.0:
      return clamp(1.0 - durbinMatrixCdf(sampleSize, statistic), 0.0, 1.0)
    return clamp(2.0 * smirnovSurvival(statistic, sampleSize), 0.0, 1.0)
  if scaledSquare >= 370.0:
    return 0.0
  if scaledSquare >= 2.2:
    return clamp(2.0 * smirnovSurvival(statistic, sampleSize), 0.0, 1.0)
  if sampleSize <= 100_000 and size * pow(statistic, 1.5) <= 1.4:
    return clamp(1.0 - durbinMatrixCdf(sampleSize, statistic), 0.0, 1.0)
  result = clamp(1.0 - pelzGoodCdf(sampleSize, statistic), 0.0, 1.0)
