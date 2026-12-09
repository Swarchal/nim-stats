## Expected values were computed with scipy.stats.multivariate_normal
## (scipy 1.18).

import std/[math, unittest]
import num
import nimstats

let
  mean = toNDArray(@[1.0, -2.0, 0.5])
  covariance = toNDArray(@[@[2.0, 0.3, -0.4], @[0.3, 1.0, 0.2], @[-0.4, 0.2, 0.5]])
  points = toNDArray(
    @[@[1.0, -2.0, 0.5], @[0.0, 0.0, 0.0], @[2.5, -1.0, 1.5], @[-1.0, -3.0, 0.0]]
  )

proc closeTo(actual, expected: float, tolerance = 1e-12): bool =
  abs(actual - expected) <= tolerance * max(1.0, abs(expected))

suite "multivariate normal":
  test "log density":
    let expected = @[
      -2.5543329830807613, -7.5899401794825705, -5.129295501821387, -4.531469414864866
    ]
    let logDensities = multivariateNormalLogPdf(points, mean, covariance)
    check logDensities.shape == @[4]
    for index in 0 ..< expected.len:
      check closeTo(logDensities[index], expected[index])

  test "density":
    let expected = @[
      0.07774407138751452, 0.00050551129300685, 0.00592073014835087, 0.01076484642008021
    ]
    let densities = multivariateNormalPdf(points, mean, covariance)
    for index in 0 ..< expected.len:
      check closeTo(densities[index], expected[index])

  test "a single point as a 1-d array":
    let density = multivariateNormalPdf(toNDArray(@[0.0, 0.0, 0.0]), mean, covariance)
    check density.size == 1
    check closeTo(density[0], 0.00050551129300685)

  test "one dimension matches the normal density":
    let density = multivariateNormalPdf(
      toNDArray(@[@[1.3]]), toNDArray(@[0.5]), toNDArray(@[@[4.0]])
    )
    check closeTo(density[0], normalPdf(1.3, 0.5, 2.0))

  test "one dimension takes a 1-d array of points, as scipy does":
    let density = multivariateNormalPdf(
      toNDArray(@[1.3, -0.2, 0.5]), toNDArray(@[0.5]), toNDArray(@[@[4.0]])
    )
    check density.size == 3
    check closeTo(density[0], normalPdf(1.3, 0.5, 2.0))
    check closeTo(density[1], normalPdf(-0.2, 0.5, 2.0))
    check closeTo(density[2], normalPdf(0.5, 0.5, 2.0))

  test "NaN propagates":
    let density = multivariateNormalPdf(toNDArray(@[0.0, NaN, 0.0]), mean, covariance)
    check density[0].isNaN

  test "invalid input":
    expect ValueError: # wrong point length
      discard multivariateNormalPdf(toNDArray(@[0.0, 0.0]), mean, covariance)
    expect ValueError: # covariance does not match the mean
      discard multivariateNormalPdf(points, toNDArray(@[0.0, 0.0]), covariance)
    expect ValueError: # not symmetric
      discard multivariateNormalPdf(
        toNDArray(@[0.0, 0.0]),
        toNDArray(@[0.0, 0.0]),
        toNDArray(@[@[1.0, 0.5], @[0.2, 1.0]]),
      )
    expect ValueError: # not positive-definite
      discard multivariateNormalPdf(
        toNDArray(@[0.0, 0.0]),
        toNDArray(@[0.0, 0.0]),
        toNDArray(@[@[1.0, 2.0], @[2.0, 1.0]]),
      )

suite "multivariateNormalSample":
  test "moments":
    seed(11)
    let draws = multivariateNormalSample(50_000, mean, covariance)
    check draws.shape == @[50_000, 3]
    let sampleMeans = mean(draws, axis = 0)
    for row in 0 ..< 3:
      check abs(sampleMeans[row] - mean[row]) < 0.03
      for column in 0 ..< 3:
        let sampleCovariance = cov(draws[All, row], draws[All, column])
        check abs(sampleCovariance - covariance[row, column]) < 0.05

  test "reproducible under seed":
    seed(12)
    let first = multivariateNormalSample(5, mean, covariance)
    seed(12)
    let second = multivariateNormalSample(5, mean, covariance)
    check first.toSeq() == second.toSeq()

  test "invalid input":
    expect ValueError:
      discard multivariateNormalSample(-1, mean, covariance)
    expect ValueError:
      discard multivariateNormalSample(
        5, toNDArray(@[0.0, 0.0]), toNDArray(@[@[1.0, 2.0], @[2.0, 1.0]])
      )
