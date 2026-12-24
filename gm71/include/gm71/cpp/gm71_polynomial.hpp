#ifndef GM71_POLYNOMIAL_HPP
#define GM71_POLYNOMIAL_HPP

#include <cstdint>
#include <vector>

#include <gm71/gm71_platform.h>

namespace gm71 {

// Exported C++ convenience class. It is intentionally a thin owner over the
// C ABI; cross-compiler C++ ABI stability is not promised. Use the C API for
// distribution across independently built toolchains.
#if defined(_MSC_VER)
#pragma warning(push)
#pragma warning(disable: 4251)
#endif
class GM71_MATH_API Polynomial {
public:
    Polynomial();
    explicit Polynomial(std::vector<uint32_t> coefficients);

    const std::vector<uint32_t>& coefficients() const noexcept;
    Polynomial multiply_ntt(const Polynomial& other) const;

private:
    std::vector<uint32_t> coefficients_;
};
#if defined(_MSC_VER)
#pragma warning(pop)
#endif

} // namespace gm71

#endif
