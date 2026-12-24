#include <gmssl/sm7/sm7_qr.h>

static int valid_bits(unsigned key_bits)
{
	return key_bits >= SM7_QR_MIN_BITS && key_bits <= SM7_QR_MAX_BITS;
}

int sm7_qr_effective_bits(unsigned key_bits, unsigned *effective)
{
	if (!effective) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits)) { gm7_set_errno(GM7_ERANGE); return 0; }
	*effective = key_bits / 2u;
	return 1;
}

int sm7_qr_search_bitlen(unsigned key_bits, unsigned *iter_bitlen)
{
	if (!iter_bitlen) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits)) { gm7_set_errno(GM7_ERANGE); return 0; }
	*iter_bitlen = (key_bits + 1u) / 2u;
	return 1;
}

int sm7_qr_strength_ok(unsigned key_bits, unsigned target_effective, int *ok)
{
	unsigned eff;
	if (!ok) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!valid_bits(key_bits)) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (target_effective > SM7_QR_MAX_BITS) { gm7_set_errno(GM7_ERANGE); return 0; }
	if (!sm7_qr_effective_bits(key_bits, &eff)) return 0;
	*ok = eff >= target_effective;
	return 1;
}
