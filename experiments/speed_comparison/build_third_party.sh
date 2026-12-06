#!/usr/bin/env bash
# Build the two published exact submodular-knapsack solvers with the D-optimal log-det oracle we added.
# Their code is not redistributed here: this script clones each repository at the commit we used,
# applies our patch (patches/), and compiles into ./build. Needs git, curl and g++ (C++23 for submodKC).
# Tested with MinGW-w64 g++ on Windows (Git Bash); the same commands work on Linux.
set -euo pipefail
HERE="$(cd "$(dirname "$0")" && pwd)"
SRC="$HERE/third_party"
mkdir -p "$SRC" "$HERE/build" "$SRC/include/argparse" "$SRC/include/nlohmann"

# Hao et al. (2025), submodKC
if [ ! -d "$SRC/submodKC" ]; then
  git clone https://github.com/Chhokmah0/submodKC.git "$SRC/submodKC"
  git -C "$SRC/submodKC" checkout 924da7a2dd95a5b8a089a7fe2e25ced771c2f0d2
  git -C "$SRC/submodKC" apply --whitespace=nowarn "$HERE/patches/hao_submodKC_logdet.patch"
fi
# header-only dependencies that submodKC's xmake build would otherwise fetch
[ -f "$SRC/include/argparse/argparse.hpp" ] || \
  curl -fsSL https://raw.githubusercontent.com/p-ranav/argparse/v3.1/include/argparse/argparse.hpp \
       -o "$SRC/include/argparse/argparse.hpp"
[ -f "$SRC/include/nlohmann/json.hpp" ] || \
  curl -fsSL https://raw.githubusercontent.com/nlohmann/json/v3.11.3/single_include/nlohmann/json.hpp \
       -o "$SRC/include/nlohmann/json.hpp"
( cd "$SRC/submodKC" && g++ -O3 -std=c++23 -DNDEBUG -static -I ../include -I src src/submodKC.cpp \
    -o "$HERE/build/submodKC_logdet.exe" )

# Muench & Raach (2025), exact solver for submodular knapsack problems
if [ ! -d "$SRC/muench_raach" ]; then
  git clone https://github.com/SabineMuench/An-exact-solver-for-submodular-knapsack-problems.git "$SRC/muench_raach"
  git -C "$SRC/muench_raach" checkout cc7fb40bbf04b844318ca61749a194e98f476105
  git -C "$SRC/muench_raach" apply --whitespace=nowarn "$HERE/patches/muench_raach_logdet.patch"
fi
( cd "$SRC/muench_raach" && g++ -O2 -std=c++17 -static -I ../include main.cpp Load.cpp functions.cpp DCOSUBSolver.cpp \
    ACRSolver.cpp LESolver.cpp EPSolver.cpp LECRSolver.cpp EPCRSolver.cpp LEEPSolver.cpp LEEPCRSolver.cpp \
    LEgSolver.cpp -o "$HERE/build/mr_logdet.exe" )

echo "built: $HERE/build/submodKC_logdet.exe and $HERE/build/mr_logdet.exe"
