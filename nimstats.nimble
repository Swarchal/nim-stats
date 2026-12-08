# Package

version = "0.1.0"
author = "Scott Warchal"
description = "Statistics functionality missing from the Nim standard library"
license = "MIT"
srcDir = "src"

# Dependencies

requires "nim >= 2.0.0"
requires "https://github.com/Swarchal/nim-num >= 0.2.0"

task docs, "Generate HTML documentation in htmldocs/":
  exec "nim doc --project --index:on --outdir:htmldocs src/nimstats.nim"
