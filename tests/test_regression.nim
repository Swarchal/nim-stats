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

suite "predict from ordinaryLeastSquares":
  let newPredictors = toNDArray(@[@[2.0, 3.0], @[11.0, 0.5]])

  test "with an intercept":
    let predictions = ordinaryLeastSquares(predictors, response).predict(newPredictors)
    check allCloseTo(predictions, @[5.604444358181408, 13.129052786968295])

  test "without an intercept":
    let fit = ordinaryLeastSquares(predictors, response, addIntercept = false)
    check allCloseTo(
      fit.predict(newPredictors), @[5.359241691359248, 13.038255696014948]
    )

  test "the fitted values reproduce the residuals":
    let fit = ordinaryLeastSquares(predictors, response)
    let residuals = response - fit.predict(predictors)
    let residualSumOfSquares = sum(residuals * residuals)
    check closeTo(
      1.0 - residualSumOfSquares / sum((response - mean(response)) ^ 2.0), fit.rSquared
    )

  test "NaN propagates":
    let predictions = ordinaryLeastSquares(predictors, response).predict(
        toNDArray(@[@[2.0, NaN], @[11.0, 0.5]])
      )
    check predictions[0].isNaN
    check not predictions[1].isNaN

  test "invalid input":
    expect ValueError:
      discard ordinaryLeastSquares(predictors, response).predict(toNDArray(@[1.0, 2.0]))
    expect ValueError:
      discard OrdinaryLeastSquaresResult().predict(newPredictors)

# Expected values for the generalized linear models were computed with
# statsmodels.api.GLM (statsmodels 0.15).
let
  hoursStudied = toNDArray(
    @[
      0.5, 0.75, 1.0, 1.25, 1.5, 1.75, 1.75, 2.0, 2.25, 2.5, 2.75, 3.0, 3.25, 3.5, 4.0,
      4.25, 4.5, 4.75, 5.0, 5.5,
    ]
  )
  passedExam = toNDArray(@[0, 0, 0, 0, 0, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 1, 1, 1, 1, 1])
  hoursSlept = toNDArray(
    @[
      7.0, 6.5, 8.0, 5.5, 6.0, 7.5, 8.0, 6.0, 7.0, 5.0, 8.5, 6.5, 7.0, 5.5, 6.0, 8.0,
      7.5, 6.5, 7.0, 8.0,
    ]
  )
  exposure = toNDArray(@[0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5])
  eventCounts = toNDArray(@[1, 0, 2, 1, 3, 2, 4, 6, 5, 9, 8, 13])
  alternatingFlag =
    toNDArray(@[0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0])

proc checkArray(actual: NDArray[float], expected: seq[float], tolerance = 1e-7) =
  check actual.size == expected.len
  for index in 0 ..< expected.len:
    check closeTo(actual[index], expected[index], tolerance)

suite "logisticRegression":
  test "one predictor":
    let fit = logisticRegression(hoursStudied, passedExam)
    check fit.converged
    checkArray(fit.coefficients, @[-4.077713430908437, 1.5046454282980366])
    checkArray(fit.standardErrors, @[1.760984311527102, 0.628716480438916])
    checkArray(fit.zStatistics, @[-2.3155875973547424, 2.393201824847381])
    checkArray(fit.pValues, @[0.02058079667783019, 0.01670205083971208])
    check closeTo(fit.deviance, 16.059756928689346, 1e-9)
    check closeTo(fit.nullDeviance, 27.72588722239781, 1e-12)
    check closeTo(fit.logLikelihood, -8.029878464344673, 1e-9)
    check closeTo(fit.aic, 20.059756928689346, 1e-9)
    check fit.residualDegreesOfFreedom == 18.0

  test "two predictors, close to separation":
    let fit =
      logisticRegression(stack([hoursStudied, hoursSlept], axis = 1), passedExam)
    check fit.converged
    checkArray(
      fit.coefficients, @[-65.10161341774183, 6.29842870196093, 7.096595778609959], 1e-5
    )
    checkArray(
      fit.standardErrors,
      @[49.83862879608166, 4.500981731122899, 5.62915111514156],
      1e-5,
    )
    checkArray(
      fit.pValues, @[0.19146820548289034, 0.16170939014510133, 0.20742175818053], 1e-5
    )
    check closeTo(fit.deviance, 5.587938956806593, 1e-6)

  test "without an intercept":
    let fit = logisticRegression(hoursStudied - 3.0, passedExam, addIntercept = false)
    checkArray(fit.coefficients, @[1.402435832943265])
    checkArray(fit.standardErrors, @[0.5753501286719511])
    check closeTo(fit.deviance, 16.50789667630696, 1e-9)
    check closeTo(fit.nullDeviance, 27.72588722239781, 1e-12)
    check closeTo(fit.aic, 18.507896676306956, 1e-9)

  test "perfect separation":
    check not logisticRegression(hoursStudied, passedExam).perfectSeparation
    let separated = toNDArray(@[0, 0, 0, 0, 1, 1, 1, 1])
    check logisticRegression(x, separated).perfectSeparation

  test "stops after maxIterations":
    let fit = logisticRegression(hoursStudied, passedExam, maxIterations = 2)
    check not fit.converged
    check fit.iterations == 2

  test "NaN propagates":
    var withNaN = hoursStudied.copy()
    withNaN[3] = NaN
    let fit = logisticRegression(withNaN, passedExam)
    check fit.coefficients.size == 2
    check fit.coefficients[0].isNaN
    check fit.pValues[1].isNaN
    check fit.deviance.isNaN

  test "invalid input":
    expect ValueError:
      discard logisticRegression(x, toNDArray(@[0, 1, 2, 0, 1, 0, 1, 0]))
    expect ValueError:
      discard logisticRegression(x, toNDArray(@[0, 1, 0]))
    expect ValueError:
      discard logisticRegression(
        stack([x, x * 2.0], axis = 1), toNDArray(@[0, 1, 0, 1, 1, 0, 1, 0])
      )
    let passedLabels = toNDArray(@[0, 1, 0, 1, 1, 0, 1, 0])
    expect ValueError:
      discard logisticRegression(x, passedLabels, maxIterations = 0)
    expect ValueError:
      discard logisticRegression(x, passedLabels, tolerance = -1.0)
    expect ValueError:
      discard logisticRegression(x, passedLabels, tolerance = NaN)

suite "poissonRegression":
  test "one predictor":
    let fit = poissonRegression(exposure, eventCounts)
    check fit.converged
    checkArray(fit.coefficients, @[-0.24080408352874172, 0.5054603559761683])
    checkArray(fit.standardErrors, @[0.4161213811206122, 0.09674266111716337])
    checkArray(fit.zStatistics, @[-0.5786871198020584, 5.224792766078804])
    checkArray(fit.pValues, @[5.6280030845637929e-01, 1.7435026503080874e-07])
    check closeTo(fit.deviance, 4.442233921020446, 1e-9)
    check closeTo(fit.nullDeviance, 37.89213032161669, 1e-12)
    check closeTo(fit.logLikelihood, -19.736317225221264, 1e-9)
    check closeTo(fit.aic, 43.47263445044253, 1e-9)

  test "two predictors":
    let fit =
      poissonRegression(stack([exposure, alternatingFlag], axis = 1), eventCounts)
    checkArray(
      fit.coefficients, @[-0.25577409554362274, 0.5025389467089518, 0.04722351520152035]
    )
    checkArray(
      fit.standardErrors, @[0.4251367049640184, 0.09807092430188073, 0.2795367627811423]
    )
    checkArray(
      fit.pValues,
      @[5.474218646924741e-01, 2.987403686556601e-07, 8.658478470959027e-01],
    )
    check closeTo(fit.deviance, 4.413635944441503, 1e-9)
    check closeTo(fit.aic, 45.44403647386358, 1e-9)

  test "invalid input":
    expect ValueError:
      discard poissonRegression(x, toNDArray(@[1, 2, -1, 0, 3, 2, 1, 4]))
    expect ValueError:
      discard poissonRegression(x, toNDArray(@[0, 0, 0, 0, 0, 0, 0, 0]))
    expect ValueError:
      discard
        poissonRegression(x, toNDArray(@[1, 2, 1, 0, 3, 2, 1, 4]), maxIterations = 0)

suite "predict from generalized linear models":
  test "logistic regression":
    let fit = logisticRegression(hoursStudied, passedExam)
    let newHours = toNDArray(@[1.0, 2.5, 4.0])
    checkArray(
      fit.predict(newHours),
      @[0.07089195990653115, 0.42162653476143125, 0.8744475023849863],
    )
    checkArray(
      fit.predict(newHours, linear = true),
      @[-2.5730680026104005, -0.31609986016334535, 1.9408682822837093],
    )

  test "without an intercept":
    let fit = logisticRegression(hoursStudied - 3.0, passedExam, addIntercept = false)
    checkArray(
      fit.predict(toNDArray(@[-2.0, -0.5, 1.0])),
      @[0.05706148728421981, 0.33154225540563803, 0.8025701339650732],
    )

  test "Poisson regression with two predictors":
    let fit =
      poissonRegression(stack([exposure, alternatingFlag], axis = 1), eventCounts)
    checkArray(
      fit.predict(toNDArray(@[@[1.0, 0.0], @[6.0, 1.0]])),
      @[1.2798781155426917, 16.554916048357626],
    )

  test "integer predictors":
    let fit = poissonRegression(exposure, eventCounts)
    check closeTo(fit.predict(toNDArray(@[2]))[0], fit.predict(toNDArray(@[2.0]))[0])

  test "NaN propagates":
    let fit = logisticRegression(hoursStudied, passedExam)
    let predictions = fit.predict(toNDArray(@[1.0, NaN]))
    check not predictions[0].isNaN
    check predictions[1].isNaN
    var withNaN = hoursStudied.copy()
    withNaN[0] = NaN
    check logisticRegression(withNaN, passedExam).predict(toNDArray(@[1.0]))[0].isNaN

  test "invalid input":
    let fit = poissonRegression(exposure, eventCounts)
    expect ValueError:
      discard fit.predict(toNDArray(@[@[1.0, 0.0]]))
    expect ValueError:
      discard GeneralizedLinearModelResult().predict(toNDArray(@[1.0]))
