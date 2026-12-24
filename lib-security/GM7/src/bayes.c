#include <gmssl/bayes/gm7_bayes.h>
#include <string.h>

static uint64_t mix64(uint64_t z)
{
	z += 0x9e3779b97f4a7c15ULL;
	z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
	z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
	return z ^ (z >> 31);
}

int gm7_bayes_key_init(GM7_BAYES_KEY *key, const uint8_t seed[16])
{
	size_t i;

	if (!key || !seed) { gm7_set_errno(GM7_EINVAL); return 0; }
	key->seed = 0;
	for (i = 0; i < 16; i++)
		key->seed = (key->seed << 8) | seed[i];
	return 1;
}

int gm7_bayes_rng(const GM7_BAYES_KEY *key, uint64_t index, uint64_t *out)
{
	if (!key || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	*out = mix64(key->seed ^ mix64(index ^ 0x5bf03635cb4a2b1dULL));
	return 1;
}

int gm7_bayes_sample(const GM7_BAYES_KEY *key, const uint32_t *weights, size_t n,
	uint64_t index, size_t *out)
{
	uint64_t total = 0, r, acc = 0;
	size_t i;

	if (!key || !weights || !out) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n == 0 || n > GM7_BAYES_MAX_CATS) { gm7_set_errno(GM7_ERANGE); return 0; }

	for (i = 0; i < n; i++) {
		if (total + weights[i] < total) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
		total += weights[i];
	}
	if (total == 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	if (!gm7_bayes_rng(key, index, &r)) return 0;
	r %= total;

	for (i = 0; i < n; i++) {
		acc += weights[i];
		if (r < acc) { *out = i; return 1; }
	}
	*out = n - 1;
	return 1;
}

int gm7_bayes_post_init(GM7_BAYES_POST *p, uint64_t alpha_milli, uint64_t beta_milli)
{
	if (!p) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (alpha_milli == 0 || beta_milli == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	memset(p, 0, sizeof(*p));
	p->alpha_milli = alpha_milli;
	p->beta_milli = beta_milli;
	return 1;
}

int gm7_bayes_observe(GM7_BAYES_POST *p, uint64_t evidence_id, int success, int *applied)
{
	if (!p) { gm7_set_errno(GM7_EINVAL); return 0; }

	if (p->has_last && p->last_evidence == evidence_id) {
		p->skipped++;
		if (applied) *applied = 0;
		return 1;
	}

	if (success) {
		if (p->alpha_milli + GM7_BAYES_SCALE < p->alpha_milli) {
			gm7_set_errno(GM7_EOVERFLOW);
			return 0;
		}
		p->alpha_milli += GM7_BAYES_SCALE;
	} else {
		if (p->beta_milli + GM7_BAYES_SCALE < p->beta_milli) {
			gm7_set_errno(GM7_EOVERFLOW);
			return 0;
		}
		p->beta_milli += GM7_BAYES_SCALE;
	}

	p->last_evidence = evidence_id;
	p->has_last = 1;
	p->applied++;
	if (applied) *applied = 1;
	return 1;
}

int gm7_bayes_mean_milli(const GM7_BAYES_POST *p)
{
	uint64_t sum;

	if (!p) { gm7_set_errno(GM7_EINVAL); return 0; }
	sum = p->alpha_milli + p->beta_milli;
	if (sum == 0) { gm7_set_errno(GM7_ESTATE); return 0; }
	return (int)((p->alpha_milli * 1000u) / sum);
}

int gm7_bayes_ess_milli(const GM7_BAYES_POST *p)
{
	if (!p) { gm7_set_errno(GM7_EINVAL); return 0; }
	return (int)(p->alpha_milli + p->beta_milli);
}
