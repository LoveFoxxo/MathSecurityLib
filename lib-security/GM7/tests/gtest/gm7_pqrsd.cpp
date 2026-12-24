// Lattice dimension reduction: the lattice must not change, only its shape.
#include <gtest/gtest.h>

#include <gmssl/pq/gm7_pqrsd.h>

static int64_t abs64(int64_t v) { return v < 0 ? -v : v; }

TEST(Pqrsd, DeterminantPreserved)
{
	// deliberately bad, skew basis
	const int64_t rows[4] = { 201, 37, 1648, 297 };
	GM7_PQ_LATTICE lat, before;
	ASSERT_EQ(gm7_pq_init(&lat, 2, rows), 1);
	ASSERT_EQ(gm7_pq_copy(&before, &lat), 1);

	int64_t det_before = 0, det_after = 0;
	ASSERT_EQ(gm7_pq_det(&before, &det_before), 1);

	int64_t U[GM7_PQ_MAX_DIM][GM7_PQ_MAX_DIM];
	ASSERT_EQ(gm7_pq_reduce(&lat, U), 1);
	ASSERT_EQ(gm7_pq_det(&lat, &det_after), 1);

	EXPECT_EQ(det_before, det_after);
	EXPECT_NE(det_before, 0);
}

TEST(Pqrsd, TransformIsUnimodular)
{
	const int64_t rows[9] = { 12, 2, 3,  4, 17, 6,  7, 8, 29 };
	GM7_PQ_LATTICE lat;
	int64_t U[GM7_PQ_MAX_DIM][GM7_PQ_MAX_DIM];

	ASSERT_EQ(gm7_pq_init(&lat, 3, rows), 1);

	int64_t before[GM7_PQ_MAX_DIM][GM7_PQ_MAX_DIM];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) before[i][j] = lat.basis[i][j];

	ASSERT_EQ(gm7_pq_reduce(&lat, U), 1);

	// reduced == U * before, entry by entry
	for (int i = 0; i < 3; i++) {
		for (int j = 0; j < 3; j++) {
			int64_t acc = 0;
			for (int k = 0; k < 3; k++) acc += U[i][k] * before[k][j];
			ASSERT_EQ(acc, lat.basis[i][j]) << "i=" << i << " j=" << j;
		}
	}

	GM7_PQ_LATTICE ulat;
	int64_t flat[9];
	for (int i = 0; i < 3; i++)
		for (int j = 0; j < 3; j++) flat[i * 3 + j] = U[i][j];
	ASSERT_EQ(gm7_pq_init(&ulat, 3, flat), 1);

	int64_t detU = 0;
	ASSERT_EQ(gm7_pq_det(&ulat, &detU), 1);
	EXPECT_EQ(abs64(detU), 1);
}

TEST(Pqrsd, BecomesReducedAndShorter)
{
	const int64_t rows[4] = { 201, 37, 1648, 297 };
	GM7_PQ_LATTICE before, after;
	ASSERT_EQ(gm7_pq_init(&before, 2, rows), 1);
	ASSERT_EQ(gm7_pq_copy(&after, &before), 1);
	ASSERT_EQ(gm7_pq_reduce(&after, nullptr), 1);

	EXPECT_EQ(gm7_pq_is_reduced(&after), 1);

	uint64_t n_before = 0, n_after = 0;
	ASSERT_EQ(gm7_pq_shortest(&before, &n_before), 1);
	ASSERT_EQ(gm7_pq_shortest(&after, &n_after), 1);
	EXPECT_LT(n_after, n_before);
	EXPECT_GE(gm7_pq_reduced_dims(&before, &after), 1);
}

TEST(Pqrsd, CovolumeIsExactSquareRoot)
{
	// det = 16 * 9 - 0 = ... use a basis with a perfect-square determinant
	const int64_t rows[4] = { 3, 0, 0, 3 };	// det = 9
	GM7_PQ_LATTICE lat;
	uint64_t root = 0;

	ASSERT_EQ(gm7_pq_init(&lat, 2, rows), 1);
	ASSERT_EQ(gm7_pq_covolume_sqrt(&lat, &root), 1);
	EXPECT_EQ(root, 3u);	// covolume = sqrt(det) = sqrt(9)

	int64_t det = 0;
	ASSERT_EQ(gm7_pq_det(&lat, &det), 1);
	EXPECT_EQ(det, 9);
}

TEST(Pqrsd, Isqrt)
{
	uint64_t cases[][2] = {
		{ 0, 0 }, { 1, 1 }, { 2, 1 }, { 3, 1 }, { 4, 2 }, { 99, 9 },
		{ 100, 10 }, { 1000000007ULL, 31622 },
	};
	for (auto &c : cases) {
		uint64_t r = 0;
		ASSERT_EQ(gm7_pq_isqrt(c[0], &r), 1);
		EXPECT_EQ(r, c[1]) << c[0];
	}
}

TEST(Pqrsd, SingularAndBadArgs)
{
	const int64_t rows[4] = { 1, 2, 2, 4 };
	GM7_PQ_LATTICE lat;
	int64_t det = 7;

	ASSERT_EQ(gm7_pq_init(&lat, 2, rows), 1);
	ASSERT_EQ(gm7_pq_det(&lat, &det), 1);
	EXPECT_EQ(det, 0);

	EXPECT_EQ(gm7_pq_init(&lat, 0, rows), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);
	EXPECT_EQ(gm7_pq_init(&lat, GM7_PQ_MAX_DIM + 1, rows), 0);
}

TEST(Pqrsd, IdentityStaysReduced)
{
	int64_t rows[16];
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++) rows[i * 4 + j] = (i == j) ? 1 : 0;

	GM7_PQ_LATTICE lat;
	ASSERT_EQ(gm7_pq_init(&lat, 4, rows), 1);
	EXPECT_EQ(gm7_pq_is_reduced(&lat), 1);
	ASSERT_EQ(gm7_pq_reduce(&lat, nullptr), 1);
	EXPECT_EQ(gm7_pq_is_reduced(&lat), 1);
	for (int i = 0; i < 4; i++)
		for (int j = 0; j < 4; j++)
			EXPECT_EQ(lat.basis[i][j], (i == j) ? 1 : 0);
}
