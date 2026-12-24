#ifndef GM7_TEST_UTIL_H
#define GM7_TEST_UTIL_H

#include <cstdint>
#include <cstddef>

/* deterministic xorshift128+ so failures are reproducible */
struct Gm7Rng {
	uint64_t s0, s1;
	explicit Gm7Rng(uint64_t seed = 0x9e3779b97f4a7c15ULL)
		: s0(seed | 1), s1(seed ^ 0xdeadbeefcafebabeULL) {}

	uint64_t next()
	{
		uint64_t x = s0, y = s1;
		s0 = y;
		x ^= x << 23;
		s1 = x ^ y ^ (x >> 17) ^ (y >> 26);
		return s1 + y;
	}
	uint32_t u32() { return static_cast<uint32_t>(next() >> 32); }
	uint32_t below(uint32_t n) { return n ? u32() % n : 0; }
	void bytes(uint8_t *p, size_t n) { for (size_t i = 0; i < n; i++) p[i] = static_cast<uint8_t>(next()); }
};

#endif
