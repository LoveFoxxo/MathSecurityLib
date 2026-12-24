/*
 *  gmssl/sm7/sm7_brute.h -- threat 2: brute-force keyspace audit.
 *
 *  What it does: account for the work of exhaustively trying keys one by
 *  one. The search space is 2^n (worst case) and 2^{n-1} on average.
 *  Given a throughput expressed as log2(keys/second), the search time is
 *  reported as a bit-length, so no huge integer or float is needed.
 *
 *  What it is NOT: a search implementation, a side-channel/timing analysis,
 *  or a guarantee that any real scheme resists offline brute force.
 */

#ifndef SM7_BRUTE_H
#define SM7_BRUTE_H

#include <stdint.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif

#define SM7_BRUTE_MAX_BITS	4096u

/*
 * Worst-case space bit-length = n; average = n-1 (n >= 1).
 * average is reported as 0 when n == 1.
 */
int sm7_brute_space_bitlen(unsigned key_bits, unsigned *worst, unsigned *average);

/*
 * Time bit-length under a given log2 throughput `log2_thru` keys/second:
 *   worst_sec_bits = max(0, n - log2_thru)
 *   avg_sec_bits   = max(0, n - 1 - log2_thru)
 * A zero result means the expected search fits in under one second under
 * the assumed throughput model.
 */
int sm7_brute_time_bitlen(unsigned key_bits, unsigned log2_thru,
	unsigned *worst_sec_bits, unsigned *avg_sec_bits);

/*
 * Margin check: does the raw key length reach target_bits? This is the
 * classical-only margin; combine with sm7_qr for the square-root view.
 */
int sm7_brute_margin_ok(unsigned key_bits, unsigned target_bits, int *ok);

#ifdef __cplusplus
}
#endif
#endif
