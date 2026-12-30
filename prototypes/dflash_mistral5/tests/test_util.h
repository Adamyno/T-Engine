// Shared test helpers: deterministic RNG, assertions, file helpers. Pure C++17, no CUDA.
#pragma once

#include <cmath>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

namespace m5test {

class TestError : public std::runtime_error {
public:
    explicit TestError(std::string msg) : std::runtime_error(std::move(msg)) {}
};

inline void check_true(bool cond, const char* expr, const char* file, int line) {
    if (!cond) {
        std::ostringstream os;
        os << file << ":" << line << ": CHECK failed: " << expr;
        throw TestError(os.str());
    }
}

#define TEST_CHECK(x) ::m5test::check_true((x), #x, __FILE__, __LINE__)

template <class A, class B>
void check_eq_impl(const A& a, const B& b, const char* sa, const char* sb, const char* file, int line) {
    if (!(a == b)) {
        std::ostringstream os;
        os << file << ":" << line << ": " << sa << " != " << sb << " (";
        if constexpr (std::is_enum_v<A>) os << static_cast<long long>(a); else os << a;
        os << " vs ";
        if constexpr (std::is_enum_v<B>) os << static_cast<long long>(b); else os << b;
        os << ")";
        throw TestError(os.str());
    }
}

#define TEST_EQ(a, b) ::m5test::check_eq_impl((a), (b), #a, #b, __FILE__, __LINE__)

inline void check_near(double a, double b, double tol, const char* sa, const char* sb, const char* file, int line) {
    if (!std::isfinite(a) || !std::isfinite(b) || std::fabs(a - b) > tol) {
        std::ostringstream os;
        os << file << ":" << line << ": " << sa << " vs " << sb << " not near: " << a << " vs " << b
           << " (diff " << std::fabs(a - b) << " > tol " << tol << ")";
        throw TestError(os.str());
    }
}

#define TEST_NEAR(a, b, tol) ::m5test::check_near((a), (b), (tol), #a, #b, __FILE__, __LINE__)

inline std::string read_text_file(const std::string& path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) throw TestError("cannot open file: " + path);
    std::ostringstream ss;
    ss << f.rdbuf();
    return ss.str();
}

struct TestRng {
    uint64_t state = 0;
    explicit TestRng(uint64_t seed = 1) : state(seed) {}

    uint64_t next_u64() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        return z ^ (z >> 31);
    }

    double uniform01() {
        return static_cast<double>(next_u64() >> 11) * (1.0 / 9007199254740992.0);
    }

    float uniform_sym(float scale = 1.0f) {
        return static_cast<float>((uniform01() * 2.0 - 1.0) * static_cast<double>(scale));
    }

    int randint(int lo, int hi_exclusive) {
        if (hi_exclusive <= lo) return lo;
        return lo + static_cast<int>(next_u64() % static_cast<uint64_t>(hi_exclusive - lo));
    }
};

inline std::string resolve_data_dir(int argc, char** argv) {
    std::vector<std::string> cands;
    if (argc > 1) cands.push_back(std::string(argv[1]));
    cands.push_back("tests/data");
    cands.push_back("prototypes/dflash_mistral5/tests/data");
    cands.push_back("/home/adam/Code/tengine-dflash2-work/repo/prototypes/dflash_mistral5/tests/data");
    for (const auto& c : cands) {
        std::ifstream f(c + "/config.json");
        if (f.good()) return c;
    }
    throw TestError("cannot locate tests/data directory");
}

}  // namespace m5test
