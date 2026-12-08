# Package

version = "0.1.0"
author = "Scott Warchal"
description = "Statistics functionality missing from the Nim standard library"
license = "MIT"
srcDir = "src"

import std/[algorithm, strutils]

# Dependencies

requires "nim >= 2.0.0"
requires "https://github.com/Swarchal/nim-num >= 0.2.0"

# Modules used only inside nimstats, left out of the documentation.
const internalModules = ["kendallcounts", "pvalues", "validation"]

task docs, "Generate HTML documentation in htmldocs/":
  rmDir "htmldocs"
  exec "nim doc --project --index:on --outdir:htmldocs src/nimstats.nim"
  for moduleName in internalModules:
    rmFile "htmldocs/nimstats/" & moduleName & ".html"
    rmFile "htmldocs/nimstats/" & moduleName & ".idx"
  # The public pages list their imports as links; unlink the removed pages.
  for page in listFiles("htmldocs/nimstats"):
    var text = readFile(page)
    for moduleName in internalModules:
      let link =
        "<a class=\"reference external\" href=\"" & moduleName & ".html\">" &
        moduleName & "</a>"
      text = text.replace(link, moduleName)
    writeFile(page, text)
  exec "nim buildIndex -o:htmldocs/theindex.html htmldocs"

task examples, "Run every program in examples/":
  var examplePaths: seq[string]
  for path in listFiles("examples"):
    if path.endsWith(".nim"):
      examplePaths.add(path)
  examplePaths.sort()
  for path in examplePaths:
    echo "=== ", path
    exec "nim r --hints:off " & path
