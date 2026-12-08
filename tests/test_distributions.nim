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

  test "gamma":
    check closeTo(gammaPdf(0.5, 2.0), 0.3032653298563167)
    check closeTo(gammaCdf(0.5, 2.0), 0.09020401043104986)
    check closeTo(gammaPdf(3.0, 0.5, 2.0), 0.05139344326792309)
    check closeTo(gammaSurvival(3.0, 0.5, 2.0), 0.08326451666355042)
    check closeTo(gammaCdf(10.0, 5.0, 1.5), 0.7943727533250826)
    check closeTo(gammaPdf(1e-3, 0.3), 42.040384855288096)
    check closeTo(gammaSurvival(100.0, 2.0), 3.75727673578106e-42)
    check closeTo(gammaQuantile(0.05, 2.0), 0.35536151069866195)
    check closeTo(gammaQuantile(0.999999, 3.0, 2.0), 38.25833637714585)
    check closeTo(gammaQuantile(1e-10, 0.5), 7.85398163397448e-21, 1e-9)
    check gammaPdf(0.0, 1.0, 2.0) == 0.5
    check gammaCdf(-1.0, 2.0) == 0.0

  test "beta":
    check closeTo(betaPdf(0.3, 2.0, 5.0), 2.1608999999999994)
    check closeTo(betaCdf(0.3, 2.0, 5.0), 0.5798250000000003)
    check closeTo(betaSurvival(0.9, 0.5, 0.5), 0.20483276469913342)
    check closeTo(betaPdf(0.9, 0.5, 0.5), 1.061032953945969)
    check closeTo(betaCdf(0.01, 10.0, 2.0), 1.0900000000000003e-19)
    check closeTo(betaPdf(0.5, 200.0, 300.0), 0.000741242405387275, 1e-10)
    check closeTo(betaSurvival(0.5, 200.0, 300.0), 3.543480264392538e-06, 1e-10)
    check closeTo(betaQuantile(0.05, 2.0, 5.0), 0.06284989170835438)
    check closeTo(betaQuantile(0.999999, 0.5, 0.5), 0.9999999999975326)
    check closeTo(betaQuantile(0.5, 200.0, 300.0), 0.39986656271411614)
    check betaPdf(1.5, 2.0, 2.0) == 0.0
    check betaPdf(0.0, 1.0, 3.0) == 3.0
    check betaCdf(1.0, 2.0, 2.0) == 1.0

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
      discard gammaPdf(1.0, 0.0)
    expect ValueError:
      discard gammaCdf(1.0, 2.0, -1.0)
    expect ValueError:
      discard betaCdf(0.5, 2.0, 0.0)
    expect ValueError:
      discard betaQuantile(1.5, 2.0, 2.0)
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

suite "more continuous distributions":
  test "log-normal":
    check closeTo(logNormalPdf(3.1, 0.8, 2.5), 0.15515234079276347)
    check closeTo(logNormalCdf(3.1, 0.8, 2.5), 0.6059925353560115)
    check closeTo(logNormalSurvival(3.1, 0.8, 2.5), 0.3940074646439885)
    check closeTo(logNormalQuantile(0.3, 0.8, 2.5), 1.6434050209114714)
    check closeTo(logNormalQuantile(0.999999, 0.8, 2.5), 112.05952226578268, 1e-10)
    check closeTo(logNormalPdf(0.5, 1.0), 0.6274960771159245)
    check closeTo(logNormalSurvival(1e6, 0.5), 2.359497088812708e-168, 1e-10)
    check closeTo(logNormalCdf(1e-6, 0.5), 2.359497088812708e-168, 1e-10)
    check closeTo(logNormalSurvival(5000.0, 1.2, 0.5), 8.252650885487823e-15, 1e-10)
    check logNormalPdf(0.0, 1.0) == 0.0
    check logNormalCdf(-1.0, 1.0) == 0.0
    check logNormalSurvival(0.0, 1.0) == 1.0
    check logNormalQuantile(0.0, 1.0) == 0.0
    check logNormalQuantile(1.0, 1.0) == Inf
    check logNormalCdf(NaN, 1.0).isNaN

  test "weibull":
    check closeTo(weibullPdf(2.2, 1.7, 3.0), 0.25276111332600154)
    check closeTo(weibullCdf(2.2, 1.7, 3.0), 0.4457935260407031)
    check closeTo(weibullSurvival(2.2, 1.7, 3.0), 0.5542064739592969)
    check closeTo(weibullQuantile(0.4, 1.7, 3.0), 2.020770276865406)
    check closeTo(weibullQuantile(1e-12, 1.7, 3.0), 2.619978487149299e-07)
    check closeTo(weibullSurvival(8.3, 2.0), 1.2062939277811313e-30)
    check closeTo(weibullPdf(0.01, 0.5), 4.524187090179797)
    check closeTo(weibullCdf(1e-6, 3.0), 9.999999999999999e-19)
    check weibullPdf(0.0, 1.0, 2.0) == 0.5
    check weibullPdf(0.0, 0.5) == Inf
    check weibullPdf(Inf, 2.0) == 0.0
    check weibullCdf(Inf, 2.0) == 1.0
    check weibullQuantile(1.0, 2.0) == Inf
    check weibullPdf(NaN, 2.0).isNaN

  test "cauchy":
    check closeTo(cauchyPdf(0.4, 1.5, 2.0), 0.1221918948882114)
    check closeTo(cauchyCdf(0.4, 1.5, 2.0), 0.3399400347612607)
    check closeTo(cauchySurvival(0.4, 1.5, 2.0), 0.6600599652387392)
    check closeTo(cauchyQuantile(0.9, 1.5, 2.0), 7.655367074350509)
    check closeTo(cauchyQuantile(0.2, 1.5, 2.0), -1.2527638409423472)
    check closeTo(cauchySurvival(1e30), 3.1830988618379067e-31)
    check closeTo(cauchyCdf(-1e30), 3.1830988618379067e-31)
    check closeTo(cauchyQuantile(1e-20), -3.183098861837907e+19)
    check closeTo(cauchyQuantile(1.0 - 1e-15), 3.183098861837907e+14, 0.1)
    check cauchyQuantile(0.5) == 0.0
    check cauchyCdf(0.0) == 0.5
    check cauchyCdf(-Inf) == 0.0
    check cauchySurvival(Inf) == 0.0
    check cauchyCdf(NaN).isNaN

  test "quantile inverts cdf":
    for probability in [1e-12, 0.001, 0.2, 0.5, 0.8, 0.999]:
      check closeTo(
        logNormalCdf(logNormalQuantile(probability, 0.8, 2.5), 0.8, 2.5), probability
      )
      check closeTo(
        weibullCdf(weibullQuantile(probability, 1.7, 3.0), 1.7, 3.0), probability
      )
      check closeTo(
        cauchyCdf(cauchyQuantile(probability, 1.5, 2.0), 1.5, 2.0), probability
      )
    # In the upper tail, round trip through the survival function.
    check closeTo(
      logNormalSurvival(logNormalQuantile(1.0 - 1e-10, 0.8), 0.8), 1e-10, 1e-6
    )
    check closeTo(weibullSurvival(weibullQuantile(1.0 - 1e-10, 1.7), 1.7), 1e-10, 1e-6)
    check closeTo(cauchySurvival(cauchyQuantile(1.0 - 1e-10)), 1e-10, 1e-6)

suite "more discrete distributions":
  test "negative binomial":
    check closeTo(negativeBinomialPmf(5, 4.0, 0.35), 0.09750502267187501)
    check closeTo(negativeBinomialCdf(5, 4.0, 0.35), 0.39110558653906247)
    check closeTo(negativeBinomialSurvival(5, 4.0, 0.35), 0.6088944134609375)
    check closeTo(negativeBinomialPmf(3, 2.5, 0.6), 0.11711901638931227)
    check closeTo(negativeBinomialCdf(3, 2.5, 0.6), 0.8700269788920341)
    check closeTo(
      negativeBinomialSurvival(120, 3.0, 0.5), 7.1723963309772695e-34, 1e-10
    )
    check closeTo(negativeBinomialPmf(4000, 5.0, 1e-3), 0.00019546407868476024, 1e-10)
    check negativeBinomialPmf(-1, 4.0, 0.35) == 0.0
    check negativeBinomialCdf(-1, 4.0, 0.35) == 0.0
    check negativeBinomialPmf(0, 4.0, 1.0) == 1.0
    check negativeBinomialSurvival(0, 4.0, 1.0) == 0.0

  test "geometric":
    check closeTo(geometricPmf(4, 0.3), 0.10289999999999998)
    check closeTo(geometricCdf(4, 0.3), 0.7599)
    check closeTo(geometricSurvival(4, 0.3), 0.24010000000000004)
    check closeTo(geometricSurvival(200, 0.3), 1.0461838291314438e-31, 1e-10)
    check closeTo(geometricCdf(3, 1e-12), 2.9999999999970004e-12)
    check geometricPmf(0, 0.3) == 0.0
    check geometricSurvival(0, 0.3) == 1.0
    check geometricPmf(1, 1.0) == 1.0
    check geometricCdf(1, 1.0) == 1.0

  test "hypergeometric":
    check closeTo(hypergeometricPmf(4, 50, 12, 15), 0.2646333330359959)
    check closeTo(hypergeometricCdf(4, 50, 12, 15), 0.7464722069534844)
    check closeTo(hypergeometricSurvival(4, 50, 12, 15), 0.2535277930465156)
    check closeTo(hypergeometricCdf(1, 50, 12, 15), 0.05842554105989519)
    check closeTo(hypergeometricSurvival(9, 50, 12, 15), 1.5115488252008661e-05)
    check closeTo(hypergeometricPmf(3, 10, 7, 6), 0.16666666666666666)
    check closeTo(hypergeometricCdf(3, 10, 7, 6), 0.16666666666666666)
    check closeTo(hypergeometricPmf(50, 200, 100, 100), 0.1124155757040421)
    check closeTo(hypergeometricSurvival(49, 200, 100, 100), 0.5562077878520212)
    check closeTo(hypergeometricCdf(55, 200, 100, 100), 0.9402096650860406)
    check closeTo(hypergeometricPmf(105, 2000, 300, 700), 0.052327356599233155, 1e-11)
    check closeTo(hypergeometricCdf(90, 2000, 300, 700), 0.027599747009456214, 1e-11)
    check closeTo(
      hypergeometricSurvival(140, 2000, 300, 700), 2.227631901131714e-06, 1e-11
    )

  test "hypergeometric tails":
    check closeTo(
      hypergeometricSurvival(80, 200, 100, 100), 2.0431816071514107e-19, 1e-11
    )
    check closeTo(hypergeometricCdf(20, 200, 100, 100), 3.3769618472569835e-18, 1e-11)
    check closeTo(
      hypergeometricSurvival(90, 200, 100, 100), 4.034712485173597e-35, 1e-11
    )
    check closeTo(hypergeometricCdf(10, 200, 100, 100), 3.3495876421120476e-33, 1e-11)

  test "hypergeometric support edges":
    # 10 items, 7 successes, 6 draws: at least 3 successes must be drawn.
    check hypergeometricPmf(2, 10, 7, 6) == 0.0
    check hypergeometricCdf(2, 10, 7, 6) == 0.0
    check hypergeometricSurvival(2, 10, 7, 6) == 1.0
    check hypergeometricPmf(7, 10, 7, 6) == 0.0
    check hypergeometricCdf(6, 10, 7, 6) == 1.0
    check hypergeometricSurvival(6, 10, 7, 6) == 0.0
    check hypergeometricPmf(0, 0, 0, 0) == 1.0
    check hypergeometricCdf(0, 0, 0, 0) == 1.0

suite "more invalid parameters":
  test "raise ValueError":
    expect ValueError:
      discard logNormalPdf(1.0, 0.0)
    expect ValueError:
      discard logNormalCdf(1.0, 1.0, -2.0)
    expect ValueError:
      discard logNormalQuantile(1.5, 1.0)
    expect ValueError:
      discard weibullPdf(1.0, -1.0)
    expect ValueError:
      discard weibullSurvival(1.0, 2.0, 0.0)
    expect ValueError:
      discard weibullQuantile(-0.1, 2.0)
    expect ValueError:
      discard cauchyPdf(1.0, 0.0, 0.0)
    expect ValueError:
      discard cauchyQuantile(NaN)
    expect ValueError:
      discard negativeBinomialPmf(1, 0.0, 0.5)
    expect ValueError:
      discard negativeBinomialCdf(1, 3.0, 0.0)
    expect ValueError:
      discard negativeBinomialSurvival(1, 3.0, 1.5)
    expect ValueError:
      discard geometricPmf(1, 0.0)
    expect ValueError:
      discard geometricCdf(1, 1.5)
    expect ValueError:
      discard hypergeometricPmf(1, -1, 0, 0)
    expect ValueError:
      discard hypergeometricCdf(1, 10, 11, 5)
    expect ValueError:
      discard hypergeometricSurvival(1, 10, 5, 11)

suite "more array versions":
  test "apply elementwise and keep shape":
    let values = toNDArray(@[0.5, 1.5, 3.0])
    let probabilities = toNDArray(@[0.1, 0.5, 0.9])
    check logNormalPdf(values, 0.8, 2.5).toSeq()[1] == logNormalPdf(1.5, 0.8, 2.5)
    check logNormalCdf(values, 0.8).toSeq()[2] == logNormalCdf(3.0, 0.8)
    check logNormalSurvival(values, 0.8).toSeq()[0] == logNormalSurvival(0.5, 0.8)
    check logNormalQuantile(probabilities, 0.8).toSeq()[2] == logNormalQuantile(
      0.9, 0.8
    )
    check weibullPdf(arange(3), 1.7, 3.0).toSeq()[2] == weibullPdf(2.0, 1.7, 3.0)
    check weibullCdf(values, 1.7).toSeq()[1] == weibullCdf(1.5, 1.7)
    check weibullSurvival(values, 1.7).toSeq()[1] == weibullSurvival(1.5, 1.7)
    check weibullQuantile(probabilities, 1.7).toSeq()[0] == weibullQuantile(0.1, 1.7)
    check cauchyPdf(zeros[float](2, 3), 1.0).shape == @[2, 3]
    check cauchyCdf(values, 1.0, 2.0).toSeq()[2] == cauchyCdf(3.0, 1.0, 2.0)
    check cauchySurvival(values).toSeq()[1] == cauchySurvival(1.5)
    check cauchyQuantile(probabilities).toSeq()[1] == 0.0
    check negativeBinomialPmf(arange(4), 4.0, 0.35).toSeq()[3] ==
      negativeBinomialPmf(3, 4.0, 0.35)
    check negativeBinomialCdf(arange(4), 4.0, 0.35).toSeq()[2] ==
      negativeBinomialCdf(2, 4.0, 0.35)
    check negativeBinomialSurvival(arange(4), 4.0, 0.35).toSeq()[1] ==
      negativeBinomialSurvival(1, 4.0, 0.35)
    check geometricPmf(arange(4), 0.3).toSeq()[0] == 0.0
    check geometricCdf(arange(4), 0.3).toSeq()[3] == geometricCdf(3, 0.3)
    check geometricSurvival(arange(4), 0.3).toSeq()[2] == geometricSurvival(2, 0.3)
    check hypergeometricPmf(arange(13), 50, 12, 15).toSeq()[4] ==
      hypergeometricPmf(4, 50, 12, 15)
    check hypergeometricCdf(arange(13), 50, 12, 15).toSeq()[12] == 1.0
    check hypergeometricSurvival(arange(13), 50, 12, 15).toSeq()[9] ==
      hypergeometricSurvival(9, 50, 12, 15)

  test "precomputed normalisers give the scalar results":
    let values = toNDArray(@[0.0, 0.3, 1.2, 4.5])
    let studentT = studentTPdf(values, 5.0).toSeq()
    let chiSquared = chiSquaredPdf(values, 3.0).toSeq()
    let fDistribution = fPdf(values, 3.0, 12.0).toSeq()
    for index, value in values.toSeq():
      check studentT[index] == studentTPdf(value, 5.0)
      check chiSquared[index] == chiSquaredPdf(value, 3.0)
      check fDistribution[index] == fPdf(value, 3.0, 12.0)
    expect ValueError:
      discard studentTPdf(values, -1.0)
    expect ValueError:
      discard fPdf(values, 3.0, 0.0)
