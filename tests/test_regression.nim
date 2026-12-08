## Expected values were computed with scipy.stats.linregress (scipy 1.18)
## and statsmodels.api.OLS (statsmodels 0.15).

import std/[math, unittest]
import num
import nimstats

let
  x = toNDArray(@[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
  y = toNDArray(@[2.1, 3.9, 6.2, 7.8, 9.7, 12.5, 13.8, 16.1])
  noisyY = toNDArray(@[5.0, 3.1, 4.4, 2.0, 6.3, 1.2, 3.3, 2.9])
  predictors = toNDArray(
    @[
      @[1.2, 3.4],
      @[2.3, 1.1],
      @[3.1, 4.5],
      @[4.8, 2.2],
      @[5.0, 5.9],
      @[6.7, 3.3],
      @[7.1, 6.8],
      @[8.4, 2.7],
      @[9.0, 7.5],
      @[10.2, 4.1],
    ]
  )
  response = toNDArray(@[4.1, 4.9, 8.2, 8.0, 12.3, 11.1, 15.0, 12.2, 17.9, 15.4])

proc closeTo(actual, expected: float, tolerance = 1e-10): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

proc allCloseTo(actual: NDArray[float], expected: seq[float]): bool =
  if actual.size != expected.len:
    return false
  for index in 0 ..< expected.len:
    if not closeTo(actual[index], expected[index]):
      return false
  return true

suite "linearRegression":
  test "strong positive relationship":
    let fit = linearRegression(x, y)
    check closeTo(fit.slope, 2.0035714285714286)
    check closeTo(fit.intercept, -0.003571428571429891)
    check closeTo(fit.rValue, 0.9985552935845785)
    check closeTo(fit.pValue, 7.530227942830152e-09)
    check closeTo(fit.slopeStandardError, 0.044015432255565395)
    check closeTo(fit.interceptStandardError, 0.2222670377146121)

  test "one-sided alternatives":
    check closeTo(linearRegression(x, y, alternative = less).pValue, 0.999999996234886)
    check closeTo(
      linearRegression(x, y, alternative = greater).pValue, 3.765113971415076e-09
    )
    check closeTo(
      linearRegression(x, noisyY, alternative = less).pValue, 0.20765396437398964
    )

  test "weak negative relationship":
    let fit = linearRegression(x, noisyY)
    check closeTo(fit.slope, -0.22619047619047622)
    check closeTo(fit.intercept, 4.542857142857143)
    check closeTo(fit.rValue, -0.3363406128229861)
    check closeTo(fit.pValue, 0.4153079287479793)
    check closeTo(fit.slopeStandardError, 0.25855359639174436)
    check closeTo(fit.interceptStandardError, 1.3056316617948487)

  test "integer input":
    let fit = linearRegression(toNDArray(@[1, 2, 3, 4]), toNDArray(@[3, 5, 7, 9]))
    check closeTo(fit.slope, 2.0)
    check closeTo(fit.intercept, 1.0)
    check closeTo(fit.rValue, 1.0)
    # scipy's tiny offset in the t statistic gives 1e-20 rather than 0.
    check closeTo(fit.pValue, 1e-20)
    check closeTo(fit.slopeStandardError, 0.0)
    check closeTo(fit.interceptStandardError, 0.0)

  test "constant y gives a flat line with undefined statistics":
    let fit = linearRegression(x, full([8], 1.0))
    check fit.slope == 0.0
    check fit.intercept == 1.0
    check fit.rValue.isNaN
    check fit.pValue.isNaN
    check fit.slopeStandardError.isNaN

  test "NaN propagates":
    let withHole = toNDArray(@[1.0, NaN, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    let fit = linearRegression(withHole, y)
    check fit.slope.isNaN
    check fit.pValue.isNaN

  test "invalid input":
    expect ValueError:
      discard linearRegression(toNDArray(@[1.0, 2.0]), toNDArray(@[3.0, 5.0]))
    expect ValueError:
      discard linearRegression(x, toNDArray(@[1.0, 2.0, 3.0]))
    expect ValueError:
      discard linearRegression(full([8], 2.0), y)

suite "ordinaryLeastSquares":
  test "with an intercept":
    let fit = ordinaryLeastSquares(predictors, response)
    check allCloseTo(
      fit.coefficients, @[0.4652867651530368, 1.1069287271541122, 0.9751000462400491]
    )
    check allCloseTo(
      fit.standardErrors,
      @[0.47147619392452994, 0.06825292808130709, 0.0998678752881445],
    )
    check allCloseTo(
      fit.tStatistics, @[0.9868722347994437, 16.218040137933283, 9.763900988447332]
    )
    check allCloseTo(
      fit.pValues, @[0.3565808114582084, 8.246864652832253e-07, 2.503841735363576e-05]
    )
    check closeTo(fit.rSquared, 0.9883459730354922)
    check closeTo(fit.adjustedRSquared, 0.9850162510456328)
    check fit.residualDegreesOfFreedom == 7.0

  test "without an intercept":
    let fit = ordinaryLeastSquares(predictors, response, addIntercept = false)
    check allCloseTo(fit.coefficients, @[1.1385983200739132, 1.0273483504038072])
    check allCloseTo(fit.standardErrors, @[0.06013989661825831, 0.0845412155617352])
    check allCloseTo(fit.tStatistics, @[18.932495466382925, 12.152041386885411])
    check allCloseTo(fit.pValues, @[6.266681852406887e-08, 1.9476155232350905e-06])
    check closeTo(fit.rSquared, 0.9981917905410325)
    check closeTo(fit.adjustedRSquared, 0.9977397381762906)
    check fit.residualDegreesOfFreedom == 8.0

  test "a single 1-d predictor agrees with linearRegression":
    let fit = ordinaryLeastSquares(x, y)
    let line = linearRegression(x, y)
    check allCloseTo(fit.coefficients, @[line.intercept, line.slope])
    check allCloseTo(
      fit.standardErrors, @[line.interceptStandardError, line.slopeStandardError]
    )
    check closeTo(fit.pValues[1], line.pValue, 1e-8)
    check closeTo(fit.rSquared, line.rValue * line.rValue)

  test "NaN propagates":
    var withHole = response.copy()
    withHole[3] = NaN
    let fit = ordinaryLeastSquares(predictors, withHole)
    check fit.coefficients.size == 3
    check fit.coefficients[0].isNaN
    check fit.pValues[2].isNaN
    check fit.rSquared.isNaN

  test "invalid input":
    expect ValueError:
      discard ordinaryLeastSquares(predictors, toNDArray(@[1.0, 2.0, 3.0]))
    expect ValueError:
      discard ordinaryLeastSquares(predictors[0 ..< 3, All], response[0 ..< 3])
    let dependent = toNDArray(@[@[1.0, 2.0], @[2.0, 4.0], @[3.0, 6.0], @[4.0, 8.0]])
    expect ValueError:
      discard ordinaryLeastSquares(dependent, toNDArray(@[1.0, 2.0, 2.5, 4.0]))
