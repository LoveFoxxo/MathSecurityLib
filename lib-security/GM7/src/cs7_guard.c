#include <gmssl/closesl/cs7_guard.h>

int cs7_add_size(size_t a, size_t b, size_t *out)
{
	if (!out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a > CS7_SIZE_SENTINEL - b) {
		*out = CS7_SIZE_SENTINEL;
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*out = a + b;
	return 1;
}

int cs7_mul_size(size_t a, size_t b, size_t *out)
{
	if (!out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (a == 0 || b == 0) { *out = 0; return 1; }
	if (a > CS7_SIZE_SENTINEL / b) {
		*out = CS7_SIZE_SENTINEL;
		gm7_set_errno(GM7_EOVERFLOW);
		return 0;
	}
	*out = a * b;
	return 1;
}

int cs7_guard_array(size_t count, size_t elem_size, size_t *bytes)
{
	if (!bytes) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (count == 0 || elem_size == 0) { *bytes = 0; return 1; }
	return cs7_mul_size(count, elem_size, bytes);
}

int cs7_range(size_t idx, size_t len)
{
	if (len == 0) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (idx >= len) { gm7_set_errno(GM7_ERANGE); return 0; }
	return 1;
}
