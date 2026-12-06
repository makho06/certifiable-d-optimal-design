#!/usr/bin/env bash
# Build the three solvers and the three CBF generators (for SCIP-SDP) into the folders the drivers expect.
# Needs a C++17 compiler (g++ or clang++). On Windows, run from Git Bash/MSYS2 with MinGW-w64, or use build.bat.
set -euo pipefail
cd "$(dirname "$0")"
CXX="${CXX:-g++}"
FLAGS="-O2 -std=c++17"
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) FLAGS="$FLAGS -static" ;; esac
build() { echo "building $2"; mkdir -p "$(dirname "$2")"; $CXX $FLAGS "$1" -o "$2"; }
build solver/dopt/src/main.cpp        experiments/dopt/doptimal_bnb.exe
build solver/dopt/dopt2cbf.cpp        experiments/dopt/scipsdp/dopt2cbf.exe
build solver/dopt_knap/src/main.cpp   experiments/dopt_knap/knap_dopt.exe
build solver/dopt_knap/knap2cbf.cpp   experiments/dopt_knap/knap2cbf.exe
build solver/dopt_fair/src/main.cpp   experiments/dopt_fair/fair_dopt.exe
build solver/dopt_fair/fair2cbf.cpp   experiments/dopt_fair/fair2cbf.exe
echo done
