#include <gm71/cpp/gm71_polynomial.hpp>

#include <cstdio>
#include <vector>

int main()
{
    const gm71::Polynomial a({1u, 2u});
    const gm71::Polynomial b({3u, 4u});
    const gm71::Polynomial c = a.multiply_ntt(b);
    const std::vector<uint32_t> expected{3u, 10u, 8u};

    if (c.coefficients() != expected) {
        std::printf("C++ exported polynomial wrapper failed\n");
        return 1;
    }
    std::printf("GM7.1 C++ wrapper OK\n");
    return 0;
}
