## Expected values were computed with scipy.stats.ecdf and
## scipy.stats.gaussian_kde (scipy 1.18).

import std/[math, unittest]
import num
import nimstats

let
  sampleWithTies = toNDArray(@[3.0, 1.0, 2.0, 2.0, 5.0, 3.0, 3.0])
  evaluationPoints = toNDArray(@[0.0, 1.0, 2.5, 3.0, 4.9, 5.0, 6.0])
  kdeSample = toNDArray(@[2.1, 3.4, 1.9, 5.6, 4.4, 3.3, 2.8, 6.1, 3.9, 4.0, 2.2, 3.1])
  kdeGrid = toNDArray(@[0.0, 1.5, 3.0, 3.35, 4.5, 7.0, 10.0])

proc closeTo(actual, expected: float, tolerance = 1e-12): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

proc checkArray(actual: NDArray[float], expected: seq[float], tolerance = 1e-12) =
  check actual.size == expected.len
  for index in 0 ..< expected.len:
    check closeTo(actual[index], expected[index], tolerance)

suite "empiricalCdf":
  test "steps at the distinct values":
    let cdf = empiricalCdf(sampleWithTies)
    check cdf.values.toSeq() == @[1.0, 2.0, 3.0, 5.0]
    checkArray(
      cdf.probabilities,
      @[0.14285714285714285, 0.42857142857142855, 0.8571428571428571, 1.0],
    )

  test "evaluate and survival":
    let cdf = empiricalCdf(sampleWithTies)
    checkArray(
      cdf.evaluate(evaluationPoints),
      @[
        0.0, 0.14285714285714285, 0.42857142857142855, 0.8571428571428571,
        0.8571428571428571, 1.0, 1.0,
      ],
    )
    checkArray(
      cdf.survival(evaluationPoints),
      @[
        1.0, 0.8571428571428572, 0.5714285714285714, 0.1428571428571429,
        0.1428571428571429, 0.0, 0.0,
      ],
    )
    check cdf.evaluate(3.0) == 6.0 / 7.0
    check cdf.evaluate(NaN).isNaN

  test "integer sample":
    let cdf = empiricalCdf(toNDArray(@[4, 1, 4, 2]))
    check cdf.evaluate(4) == 1.0
    check cdf.evaluate(3.9) == 0.5

  test "invalid input":
    expect ValueError:
      discard empiricalCdf(toNDArray(newSeq[float]()))
    expect ValueError:
      discard empiricalCdf(toNDArray(@[1.0, NaN]))

suite "gaussianKde":
  test "Scott's rule":
    let density = gaussianKde(kdeSample)
    check closeTo(density.bandwidthFactor, 0.6083643418932058)
    checkArray(
      density.evaluate(kdeGrid),
      @[
        5.0374770705133281e-03, 1.1983358306861647e-01, 2.7017790436741418e-01,
        2.7103795313445933e-01, 1.7305266439856060e-01, 3.1491230284470290e-02,
        3.4126697897991027e-07,
      ],
      1e-10,
    )
    check closeTo(density.integrateBetween(2.0, 4.0), 0.4985015506457343)
    check closeTo(density.integrateBetween(-Inf, 3.0), 0.38463603385332934)
    check closeTo(density.integrateBetween(-Inf, Inf), 1.0)

  test "Silverman's rule":
    let density = gaussianKde(kdeSample, silvermanBandwidth)
    check closeTo(density.bandwidthFactor, 0.6443940149772542)
    checkArray(
      density.evaluate(kdeGrid),
      @[
        6.7887530890577193e-03, 1.2094347842313802e-01, 2.6516328785107068e-01,
        2.6559760055401760e-01, 1.7471326396231512e-01, 3.2972815007765860e-02,
        1.1735614713150124e-06,
      ],
      1e-10,
    )
    check closeTo(density.integrateBetween(2.0, 4.0), 0.4896804179220027)

  test "a fixed bandwidth factor":
    let density = gaussianKde(kdeSample, bandwidthFactor = 0.5)
    checkArray(
      density.evaluate(kdeGrid),
      @[
        1.3429183685701894e-03, 1.1602369819222899e-01, 2.8295388982861130e-01,
        2.8767812850894958e-01, 1.6578413780345241e-01, 2.5288716099141042e-02,
        1.4271047350828997e-09,
      ],
      1e-10,
    )
    check closeTo(density.integrateBetween(-Inf, 3.0), 0.38146231058556623)

  test "evaluating at NaN":
    check gaussianKde(kdeSample).evaluate(NaN).isNaN

  test "invalid input":
    expect ValueError:
      discard gaussianKde(toNDArray(@[1.0]))
    expect ValueError:
      discard gaussianKde(toNDArray(@[2.0, 2.0, 2.0]))
    expect ValueError:
      discard gaussianKde(toNDArray(@[1.0, NaN, 2.0]))
    expect ValueError:
      discard gaussianKde(kdeSample, bandwidthFactor = 0.0)
