## Expected values were computed with scipy.stats.

import std/[math, unittest]
import num
import nimstats

proc closeTo(actual, expected: float, tolerance = 1e-12): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

suite "special functions":
  test "incomplete gamma":
    check closeTo(regularizedLowerIncompleteGamma(2.5, 1.7), 0.36143007689620493)
    check closeTo(regularizedUpperIncompleteGamma(10.0, 15.0), 0.06985366069940986)

  test "incomplete beta":
    check closeTo(regularizedIncompleteBeta(2.5, 4.0, 0.3), 0.3521975859067672)
    check closeTo(regularizedIncompleteBeta(50.0, 30.0, 0.7), 0.9207207761763279)

suite "continuous distributions":
  test "normal":
    check closeTo(normalPdf(1.3, 2.0, 1.5), 0.23852228611197934)
    check closeTo(normalCdf(1.3, 2.0, 1.5), 0.32036919090127036)
    check closeTo(normalQuantile(0.975), 1.959963984540054)
    check closeTo(normalQuantile(1e-10), -6.361340902404056)
    check closeTo(normalQuantile(0.3, 2.0, 1.5), 1.2133992309379387)
    check normalQuantile(0.0) == -Inf

  test "student t":
    check closeTo(studentTPdf(1.2, 5.0), 0.1776586134649355)
    check closeTo(studentTCdf(-1.2, 5.0), 0.14194552835305124)
    check closeTo(studentTCdf(2.5, 3.5), 0.962152678095255)
    check closeTo(studentTQuantile(0.975, 10.0), 2.228138851986274)
    check closeTo(studentTQuantile(0.01, 2.5), -5.353111173030874)

  test "chi-squared":
    check closeTo(chiSquaredPdf(3.3, 4.0), 0.15844117461212218)
    check closeTo(chiSquaredCdf(3.3, 4.0), 0.49106774215500126)
    check closeTo(chiSquaredCdf(25.0, 30.0), 0.2749681158193996)
    check closeTo(chiSquaredQuantile(0.95, 3.0), 7.814727903251179)
    check closeTo(chiSquaredQuantile(0.05, 50.0), 34.76425168350175)

  test "F":
    check closeTo(fPdf(1.5, 3.0, 12.0), 0.2472247988635706)
    check closeTo(fCdf(1.5, 3.0, 12.0), 0.7354051636782509)
    check closeTo(fQuantile(0.95, 4.0, 20.0), 2.8660814020156584)
    check closeTo(fQuantile(0.1, 2.5, 7.0), 0.15129300237991883)

  test "uniform":
    check uniformPdf(0.5, 0.0, 2.0) == 0.5
    check uniformCdf(1.5, 1.0, 3.0) == 0.25
    check uniformQuantile(0.25, 1.0, 3.0) == 1.5

  test "exponential":
    check closeTo(exponentialCdf(0.7, 2.5), 0.8262260565495548)
    check closeTo(exponentialQuantile(0.9, 2.5), 0.9210340371976184)

  test "quantile inverts cdf":
    for probability in [0.001, 0.2, 0.5, 0.8, 0.999]:
      check closeTo(normalCdf(normalQuantile(probability)), probability)
      check closeTo(studentTCdf(studentTQuantile(probability, 7.0), 7.0), probability)
      check closeTo(
        chiSquaredCdf(chiSquaredQuantile(probability, 7.0), 7.0), probability
      )
      check closeTo(fCdf(fQuantile(probability, 3.0, 9.0), 3.0, 9.0), probability)

suite "discrete distributions":
  test "binomial":
    check closeTo(binomialPmf(3, 10, 0.3), 0.2668279319999998)
    check closeTo(binomialCdf(3, 10, 0.3), 0.6496107184000002)
    check closeTo(binomialCdf(55, 100, 0.5), 0.8643734879630823)
    check binomialPmf(0, 5, 0.0) == 1.0
    check binomialCdf(10, 10, 0.3) == 1.0

  test "poisson":
    check closeTo(poissonPmf(4, 3.2), 0.17809278666174716)
    check closeTo(poissonCdf(4, 3.2), 0.7806125110673042)
    check closeTo(poissonCdf(120, 100.0), 0.9773306709216473)
    check poissonPmf(-1, 3.2) == 0.0

suite "invalid parameters":
  test "raise ValueError":
    expect ValueError:
      discard normalPdf(0.0, 0.0, -1.0)
    expect ValueError:
      discard studentTCdf(0.0, 0.0)
    expect ValueError:
      discard chiSquaredQuantile(1.5, 3.0)
    expect ValueError:
      discard binomialPmf(1, -1, 0.5)
    expect ValueError:
      discard poissonCdf(1, -2.0)

suite "array versions":
  test "apply elementwise and keep shape":
    let expected = [
      0.022750131948179195, 0.15865525393145707, 0.5, 0.8413447460685429,
      0.9772498680518208,
    ]
    let cdfs = normalCdf(linspace(-2.0, 2.0, 5)).toSeq()
    for index in 0 ..< expected.len:
      check closeTo(cdfs[index], expected[index])
    check studentTPdf(zeros[float](2, 3), 4.0).shape == @[2, 3]
    check normalPdf(arange(3), 1.0, 2.0).toSeq()[1] == normalPdf(1.0, 1.0, 2.0)
    check poissonPmf(arange(4), 3.2).toSeq()[3] == poissonPmf(3, 3.2)
    check binomialCdf(arange(11), 10, 0.3).toSeq()[10] == 1.0
    let probabilities = toNDArray(@[0.1, 0.5, 0.9])
    check closeTo(
      chiSquaredQuantile(probabilities, 3.0).toSeq()[1], chiSquaredQuantile(0.5, 3.0)
    )

suite "survival functions":
  test "match scipy far into the upper tail":
    check closeTo(normalSurvival(9.0), 1.1285884059538324e-19)
    check closeTo(studentTSurvival(30.0, 4.0), 3.6764280488306595e-06)
    check closeTo(chiSquaredSurvival(150.0, 10.0), 3.727485055062505e-27)
    check closeTo(fSurvival(60.0, 3.0, 12.0), 1.700496709594514e-07)
    check closeTo(binomialSurvival(3, 10, 0.3), 0.3503892815999998)
    check closeTo(poissonSurvival(4, 3.2), 0.2193874889326958)
    check closeTo(exponentialSurvival(0.7, 2.5), 0.17377394345044517)
    check uniformSurvival(1.5, 1.0, 3.0) == 0.75

  test "array versions":
    check normalSurvival(zeros[float](3)).toSeq() == @[0.5, 0.5, 0.5]

suite "review regressions":
  test "upper tail quantiles are accurate":
    let probability = 1.0 - 1e-12
    check closeTo(studentTQuantile(probability, 5.0), 393.9587026499902, 1e-9)
    check closeTo(normalQuantile(probability), 7.0344869100478356)
    check closeTo(chiSquaredQuantile(probability, 3.0), 58.9198006659047, 1e-9)
    check closeTo(fQuantile(1.0 - 1e-10, 3.0, 12.0), 217.83945624623408, 1e-9)

  test "uniformPdf propagates NaN":
    check uniformPdf(NaN).isNaN
    check uniformPdf(toNDArray(@[0.5, NaN])).toSeq()[1].isNaN

  test "infinite values":
    check studentTCdf(-Inf, 5.0) == 0.0
    check studentTSurvival(Inf, 5.0) == 0.0
    check studentTCdf(Inf, 1e9) == 1.0
    check fCdf(Inf, 3.0, 4.0) == 1.0
    check fSurvival(Inf, 3.0, 4.0) == 0.0
    check chiSquaredCdf(Inf, 3.0) == 1.0
    check chiSquaredSurvival(Inf, 3.0) == 0.0

  test "NaN gives NaN rather than a convergence error":
    check chiSquaredCdf(NaN, 3.0).isNaN
    check studentTCdf(NaN, 3.0).isNaN
    check fSurvival(NaN, 3.0, 4.0).isNaN

  test "very large degrees of freedom stay accurate":
    check closeTo(studentTCdf(-5.0, 4.1e5), 2.8676944111659245e-07)
    check closeTo(studentTCdf(-30.0, 4.1e5), 8.043634658745395e-198, 1e-11)
    check closeTo(studentTCdf(-5.0, 1e6), 2.8669989354453723e-07, 1e-10)
    check closeTo(studentTCdf(-3.0, 1e10), 0.001349898034953979)
    check closeTo(studentTCdf(-5.0, 1e12), 2.866515719275125e-07)
    check closeTo(chiSquaredCdf(1e7 + 6000.0, 1e7), 0.9101244218134771)
    check closeTo(chiSquaredSurvival(1e7 + 20000.0, 1e7), 3.923670597284555e-06, 1e-11)
    check closeTo(logBeta(0.5, 5e11), -12.896572024759351)
    check closeTo(logBeta(1e8, 2e8), -190954258.57711312)

  test "shape parameters too large to converge raise ValueError":
    expect ValueError:
      discard chiSquaredCdf(1e12, 1e12)
