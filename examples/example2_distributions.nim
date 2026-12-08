## Probability distributions: densities, probabilities, quantiles and tails.
##
## Run with: nim r examples/example2_distributions.nim

import std/strformat
import num, nimstats

# Adult heights are roughly normal with mean 170 cm and sd 8 cm.
echo "Heights ~ Normal(170, 8)"
echo &"  P(height <= 180)     = {normalCdf(180.0, 170.0, 8.0):.4f}"
echo &"  P(height > 190)      = {normalSurvival(190.0, 170.0, 8.0):.4f}"
echo &"  95th percentile      = {normalQuantile(0.95, 170.0, 8.0):.2f} cm"

# Critical values for tests and confidence intervals.
echo "\nCritical values"
echo &"  z for a two-sided 95% interval:      {normalQuantile(0.975):.4f}"
echo &"  t with 9 degrees of freedom:         {studentTQuantile(0.975, 9.0):.4f}"
echo &"  chi-squared, 3 df, 5% upper tail:    {chiSquaredQuantile(0.95, 3.0):.4f}"
echo &"  F with (2, 27) df, 5% upper tail:    {fQuantile(0.95, 2.0, 27.0):.4f}"

# Survival functions stay accurate far into the tail, where 1 - cdf would
# round to zero.
echo "\nFar tails"
echo &"  1 - normalCdf(10)   = {1.0 - normalCdf(10.0)}"
echo &"  normalSurvival(10)  = {normalSurvival(10.0)}"

# Every function also takes an array and works element by element.
let zScores = linspace(-3.0, 3.0, 7)
echo &"\nnormal pdf at {zScores.toSeq()}:"
echo &"  {normalPdf(zScores).toSeq()}"

# Waiting times: buses arrive on average every 12 minutes.
let busRate = 1.0 / 12.0
echo "\nWaiting for a bus ~ Exponential(rate = 1/12)"
echo &"  P(wait more than 20 minutes) = {exponentialSurvival(20.0, busRate):.4f}"
echo &"  median wait                  = {exponentialQuantile(0.5, busRate):.2f} minutes"

# Discrete distributions.
echo "\nA fair coin tossed 20 times"
echo &"  P(exactly 10 heads)  = {binomialPmf(10, 20, 0.5):.4f}"
echo &"  P(at most 5 heads)   = {binomialCdf(5, 20, 0.5):.4f}"
echo &"  P(more than 15)      = {binomialSurvival(15, 20, 0.5):.6f}"

echo "\nA call centre receives 4 calls a minute on average"
echo &"  P(no calls in a minute)     = {poissonPmf(0, 4.0):.4f}"
echo &"  P(more than 8 in a minute)  = {poissonSurvival(8, 4.0):.4f}"

# Drawing 5 cards: the chance of 2 or more aces.
echo "\nDealing 5 cards from a 52-card deck with 4 aces"
echo &"  P(2 or more aces) = {hypergeometricSurvival(1, 52, 4, 5):.4f}"
