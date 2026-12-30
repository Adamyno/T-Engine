#!/usr/bin/env bash
# Laptop CPU-only unit tests for the DFlash2 mistral5 prototype.
# Never invokes nvcc, CUDA, or network access.
set -euo pipefail

MOD="$(cd "$(dirname "$0")/.." ; pwd)"
BUILD_DIR="${BUILD_DIR:-/home/adam/Code/tengine-dflash2-work/build/cpu_tests}"
DATA_DIR="${DATA_DIR:-$MOD/tests/data}"

mkdir -p "$BUILD_DIR"
cd "$MOD"

echo "== 1. Syntax-only checks with strict warnings (no CUDA headers) =="
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -fsyntax-only dflash2_weights.cpp
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -fsyntax-only dflash2_selector.cpp
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -fsyntax-only dflash2_drafter.cpp
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -fsyntax-only dflash2_host.cpp
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror -fsyntax-only tests/test_drafter_interface.cpp

# m5 engine builds host TUs with -std=c++20 on server: verify C++20 strict-warnings cleanliness of all host TUs and CUDA-free headers too.
for f in dflash2_weights.cpp dflash2_selector.cpp dflash2_drafter.cpp dflash2_host.cpp tests/test_drafter_interface.cpp; do
    g++ -O3 -std=c++20 -pthread -Wall -Wextra -Werror -fsyntax-only "$f"
done
echo '#include "dfl2_gpu_runner.h"' | g++ -x c++ -std=c++17 -pthread -Wall -Wextra -Werror -I. -fsyntax-only -
echo '#include "dfl2_gpu_runner.h"' | g++ -x c++ -std=c++20 -pthread -Wall -Wextra -Werror -I. -fsyntax-only -

SRCS_CORE="dflash2_weights.cpp dflash2_selector.cpp dflash2_drafter.cpp dflash2_host.cpp"

echo "== 2. Optimized release builds (-O3 -std=c++17 -pthread -Wall -Wextra -Werror) =="
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror tests/test_math_config_st.cpp dflash2_weights.cpp -o "$BUILD_DIR/test_math_config_st"
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror tests/test_model_orchestrator.cpp $SRCS_CORE -o "$BUILD_DIR/test_model_orchestrator"
g++ -O3 -std=c++17 -pthread -Wall -Wextra -Werror tests/test_drafter_interface.cpp $SRCS_CORE -o "$BUILD_DIR/test_drafter_interface"

echo "== 3. Run release suites (including real H=3072 geometry smoke) =="
"$BUILD_DIR/test_math_config_st" "$DATA_DIR"
DFL2_BIG_SMOKE=1 "$BUILD_DIR/test_model_orchestrator"
"$BUILD_DIR/test_drafter_interface"

echo "== 4. Sanitizer builds (-O1 -g -fsanitize=address,undefined) =="
g++ -O1 -g -std=c++17 -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror tests/test_math_config_st.cpp dflash2_weights.cpp -o "$BUILD_DIR/test_math_asan"
g++ -O1 -g -std=c++17 -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror tests/test_model_orchestrator.cpp $SRCS_CORE -o "$BUILD_DIR/test_model_asan"
g++ -O1 -g -std=c++17 -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Werror tests/test_drafter_interface.cpp $SRCS_CORE -o "$BUILD_DIR/test_drafter_interface_asan"

echo "== 5. Run sanitizer suites =="
"$BUILD_DIR/test_math_asan" "$DATA_DIR"
"$BUILD_DIR/test_model_asan" "$DATA_DIR"
"$BUILD_DIR/test_drafter_interface_asan"

echo "ALL CPU TEST STAGES PASSED"
