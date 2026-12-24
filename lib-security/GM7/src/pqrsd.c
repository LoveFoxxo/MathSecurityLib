#include <gmssl/pq/gm7_pqrsd.h>
#include <string.h>

#define DIM	GM7_PQ_MAX_DIM
#define D2SIZE	(DIM * DIM)

/* ---- integer helpers ------------------------------------------------ */

static int mul_overflow(int64_t a, int64_t b, int64_t *out)
{
	if (a == 0 || b == 0) { *out = 0; return 0; }
	if (a == -1 && b == INT64_MIN) return 1;
	if (b == -1 && a == INT64_MIN) return 1;
	*out = a * b;
	if (*out / b != a) return 1;
	return 0;
}

int gm7_pq_isqrt(uint64_t v, uint64_t *root)
{
	uint64_t x, y;

	if (!root) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (v < 2) { *root = v; return 1; }

	x = v;
	y = (x + 1) / 2;
	while (y < x) {
		x = y;
		y = (x + v / x) / 2;
	}
	*root = x;
	return 1;
}

int gm7_pq_init(GM7_PQ_LATTICE *lat, int n, const int64_t *rows)
{
	int i, j;

	if (!lat || !rows) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (n <= 0 || n > GM7_PQ_MAX_DIM) { gm7_set_errno(GM7_ERANGE); return 0; }

	memset(lat, 0, sizeof(*lat));
	lat->n = n;
	for (i = 0; i < n; i++)
		for (j = 0; j < n; j++)
			lat->basis[i][j] = rows[i * n + j];
	return 1;
}

int gm7_pq_copy(GM7_PQ_LATTICE *dst, const GM7_PQ_LATTICE *src)
{
	if (!dst || !src) { gm7_set_errno(GM7_EINVAL); return 0; }
	*dst = *src;
	return 1;
}

/* fraction-free (Bareiss) determinant, exact or EOVERFLOW */
int gm7_pq_det(const GM7_PQ_LATTICE *lat, int64_t *det)
{
	int64_t m[DIM][DIM];
	int64_t prev = 1, prod, t;
	int n, i, j, k, sign = 1;

	if (!lat || !det) { gm7_set_errno(GM7_EINVAL); return 0; }
	n = lat->n;
	if (n <= 0 || n > GM7_PQ_MAX_DIM) { gm7_set_errno(GM7_ERANGE); return 0; }

	for (i = 0; i < n; i++)
		for (j = 0; j < n; j++)
			m[i][j] = lat->basis[i][j];

	for (k = 0; k < n - 1; k++) {
		if (m[k][k] == 0) {
			int swap = -1;
			for (i = k + 1; i < n; i++)
				if (m[i][k] != 0) { swap = i; break; }
			if (swap < 0) { *det = 0; return 1; }
			for (j = 0; j < n; j++) {
				int64_t tmp = m[k][j];
				m[k][j] = m[swap][j];
				m[swap][j] = tmp;
			}
			sign = -sign;
		}
		for (i = k + 1; i < n; i++) {
			for (j = k + 1; j < n; j++) {
				if (mul_overflow(m[i][j], m[k][k], &prod)) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
				if (mul_overflow(m[i][k], m[k][j], &t)) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
				{
					int64_t num = prod - t;
					if (prev == 0) { gm7_set_errno(GM7_EOVERFLOW); return 0; }
					m[i][j] = num / prev;
				}
			}
			m[i][k] = 0;
		}
		prev = m[k][k];
	}
	*det = sign * m[n - 1][n - 1];
	return 1;
}

int gm7_pq_covolume_sqrt(const GM7_PQ_LATTICE *lat, uint64_t *root)
{
	int64_t d;
	uint64_t v;

	if (!root) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (!gm7_pq_det(lat, &d)) return 0;
	v = (uint64_t)(d < 0 ? -d : d);
	return gm7_pq_isqrt(v, root);
}

int gm7_pq_shortest(const GM7_PQ_LATTICE *lat, uint64_t *norm2)
{
	uint64_t best = 0;
	int n, i, j;

	if (!lat || !norm2) { gm7_set_errno(GM7_EINVAL); return 0; }
	n = lat->n;
	for (i = 0; i < n; i++) {
		uint64_t s = 0;
		for (j = 0; j < n; j++) {
			int64_t v = lat->basis[i][j];
			s += (uint64_t)(v * v);
		}
		if (i == 0 || s < best) best = s;
	}
	*norm2 = best;
	return 1;
}

/* ---- Gram-Schmidt (long double, verification is separate) ----------- */

static int gs(const GM7_PQ_LATTICE *lat, long double *bstar, long double *mu, long double *bn)
{
	int n = lat->n, i, j, k;

	for (i = 0; i < n; i++) {
		for (k = 0; k < n; k++) bstar[i * n + k] = (long double)lat->basis[i][k];
		for (j = 0; j < i; j++) {
			long double dot = 0;
			for (k = 0; k < n; k++) dot += (long double)lat->basis[i][k] * bstar[j * n + k];
			if (bn[j] == 0) { gm7_set_errno(GM7_EINVAL); return 0; }
			mu[i * n + j] = dot / bn[j];
			for (k = 0; k < n; k++) bstar[i * n + k] -= mu[i * n + j] * bstar[j * n + k];
		}
		bn[i] = 0;
		for (k = 0; k < n; k++) bn[i] += bstar[i * n + k] * bstar[i * n + k];
		if (bn[i] <= 0) { gm7_set_errno(GM7_EINVAL); return 0; }
	}
	return 1;
}

int gm7_pq_is_reduced(const GM7_PQ_LATTICE *lat)
{
	long double bstar[D2SIZE], mu[D2SIZE], bn[DIM];
	int n, i, j;

	if (!lat) { gm7_set_errno(GM7_EINVAL); return 0; }
	n = lat->n;
	if (!gs(lat, bstar, mu, bn)) return 0;

	for (i = 1; i < n; i++) {
		for (j = 0; j < i; j++)
			if (mu[i * n + j] > 0.5L || mu[i * n + j] < -0.5L) return 0;
		if (bn[i] < (0.75L - mu[i * n + i - 1] * mu[i * n + i - 1]) * bn[i - 1]) return 0;
	}
	return 1;
}

int gm7_pq_reduce(GM7_PQ_LATTICE *lat, int64_t unimod[DIM][DIM])
{
	long double bstar[D2SIZE], mu[D2SIZE], bn[DIM];
	int64_t u[DIM][DIM];
	int n, i, j, k, guard = 0;
	int64_t q;

	if (!lat) { gm7_set_errno(GM7_EINVAL); return 0; }
	n = lat->n;
	if (n <= 0 || n > GM7_PQ_MAX_DIM) { gm7_set_errno(GM7_ERANGE); return 0; }

	for (i = 0; i < DIM; i++)
		for (j = 0; j < DIM; j++)
			u[i][j] = (i == j) ? 1 : 0;

	if (!gs(lat, bstar, mu, bn)) return 0;

	k = 1;
	while (k < n) {
		if (++guard > 200000) { gm7_set_errno(GM7_ESTATE); return 0; }

		for (j = k - 1; j >= 0; j--) {
			long double v = mu[k * n + j];
			q = (int64_t)(v < 0 ? -(long double)(int64_t)(-v + 0.5L)
					   : (long double)(int64_t)(v + 0.5L));
			if (q != 0) {
				for (i = 0; i < n; i++) {
					lat->basis[k][i] -= q * lat->basis[j][i];
					u[k][i] -= q * u[j][i];
				}
				if (!gs(lat, bstar, mu, bn)) return 0;
			}
		}

		if (bn[k] >= (0.75L - mu[k * n + k - 1] * mu[k * n + k - 1]) * bn[k - 1]) {
			k++;
		} else {
			int64_t t;
			for (i = 0; i < n; i++) {
				t = lat->basis[k][i];
				lat->basis[k][i] = lat->basis[k - 1][i];
				lat->basis[k - 1][i] = t;
				t = u[k][i];
				u[k][i] = u[k - 1][i];
				u[k - 1][i] = t;
			}
			if (!gs(lat, bstar, mu, bn)) return 0;
			k = k > 1 ? k - 1 : 1;
		}
	}

	if (unimod)
		for (i = 0; i < DIM; i++)
			for (j = 0; j < DIM; j++)
				unimod[i][j] = u[i][j];
	return 1;
}

int gm7_pq_reduced_dims(const GM7_PQ_LATTICE *before, const GM7_PQ_LATTICE *after)
{
	int n, i, count = 0;

	if (!before || !after) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (before->n != after->n) { gm7_set_errno(GM7_EINVAL); return 0; }
	n = before->n;

	for (i = 0; i < n; i++) {
		int64_t a = 0, b = 0;
		int j;
		for (j = 0; j < n; j++) {
			a += before->basis[i][j] * before->basis[i][j];
			b += after->basis[i][j] * after->basis[i][j];
		}
		if (b < a) count++;
	}
	return count;
}
