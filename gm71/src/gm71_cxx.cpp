#include <gm71/cpp/gm71_polynomial.hpp>
#include <gm71/math/gm71_ntt.h>
#include <gmssl/gm7_core.h>

#include <stdexcept>

namespace gm71 {

Polynomial::Polynomial() = default;

Polynomial::Polynomial(std::vector<uint32_t> coefficients)
    : coefficients_(std::move(coefficients))
{
}

const std::vector<uint32_t>& Polynomial::coefficients() const noexcept
{
    return coefficients_;
}

Polynomial Polynomial::multiply_ntt(const Polynomial& other) const
{
    if (coefficients_.empty() || other.coefficients_.empty()) {
        throw std::invalid_argument("empty polynomial");
    }

    const size_t need = coefficients_.size() + other.coefficients_.size() - 1;
    std::vector<uint32_t> result(need);

    if (!gm71_poly_mul_ntt(result.data(), result.size(),
            coefficients_.data(), coefficients_.size(),
            other.coefficients_.data(), other.coefficients_.size())) {
        throw std::runtime_error(gm7_strerror(gm7_errno()));
    }

    return Polynomial(std::move(result));
}

} // namespace gm71
