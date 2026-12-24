#include <gmssl/sm7/sm7_brute.h>

static int valid_bits(unsigned key_bits)
{
	return key_bits >= 1u && key_bits <= SM7_BRUTE_MAX_BITS;
}

int sm7_brute_space_bitlen(unsigned key_bits, unsigned *worst, unsigned *average)
{
	if (!worst || !average) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits)) { gm7_set_errno(GM7_ERANGE); return 0; }
	*worst = key_bits;
	*average = (key_bits > 1u) ? key_bits - 1u : 0u;
	return 1;
}

int sm7_brute_time_bitlen(unsigned key_bits, unsigned log2_thru,
	unsigned *worst_sec_bits, unsigned *avg_sec_bits)
{
	unsigned worst_space, avg_space;

	if (!worst_sec_bits || !avg_sec_bits) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits)) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (log2_thru > SM7_BRUTE_MAX_BITS) { gm7_set_errno(GM7_ERANGE); return 0; }

	if (!sm7_brute_space_bitlen(key_bits, &worst_space, &avg_space)) return 0;
	*worst_sec_bits = (worst_space > log2_thru) ? worst_space - log2_thru : 0u;
	*avg_sec_bits = (avg_space > log2_thru) ? avg_space - log2_thru : 0u;
	return 1;
}

int sm7_brute_margin_ok(unsigned key_bits, unsigned target_bits, int *ok)
{
	if (!ok) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits) || target_bits > SM7_BRUTE_MAX_BITS) {
		gm7_set_errno(GM7_ERANGE);
		return 0;
	}
	*ok = key_bits >= target_bits;
	return 1;
}
