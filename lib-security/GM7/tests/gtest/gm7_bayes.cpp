// Bayesian layer: order-independent sampling, idempotent posterior.
#include <gtest/gtest.h>

#include <map>
#include <vector>

#include <gmssl/bayes/gm7_bayes.h>

#include "gm7_test_util.h"

static GM7_BAYES_KEY make_key()
{
	uint8_t seed[16];
	Gm7Rng rng(42);
	rng.bytes(seed, sizeof(seed));
	GM7_BAYES_KEY k;
	gm7_bayes_key_init(&k, seed);
	return k;
}

TEST(Bayes, RngIsCounterBased)
{
	GM7_BAYES_KEY k = make_key();
	uint64_t a = 0, b = 0, c = 0;

	ASSERT_EQ(gm7_bayes_rng(&k, 100, &a), 1);
	ASSERT_EQ(gm7_bayes_rng(&k, 100, &b), 1);
	ASSERT_EQ(gm7_bayes_rng(&k, 101, &c), 1);
	EXPECT_EQ(a, b);
	EXPECT_NE(a, c);

	// no hidden state: recomputing later gives the same value
	uint64_t d = 0;
	for (int i = 0; i < 1000; i++) gm7_bayes_rng(&k, static_cast<uint64_t>(i), &d);
	ASSERT_EQ(gm7_bayes_rng(&k, 100, &d), 1);
	EXPECT_EQ(a, d);
}

TEST(Bayes, SamplingIsOrderIndependent)
{
	GM7_BAYES_KEY k = make_key();
	const uint32_t w[4] = { 1, 5, 3, 7 };
	std::vector<size_t> forward(500), reverse(500);

	for (size_t i = 0; i < 500; i++) {
		ASSERT_EQ(gm7_bayes_sample(&k, w, 4, i, &forward[i]), 1);
	}
	for (size_t j = 500; j-- > 0;) {
		ASSERT_EQ(gm7_bayes_sample(&k, w, 4, j, &reverse[j]), 1);
	}
	EXPECT_EQ(forward, reverse);
}

TEST(Bayes, SamplingIsThreadSplitSafe)
{
	// splitting the index space across workers must reproduce the serial run
	GM7_BAYES_KEY k = make_key();
	const uint32_t w[3] = { 2, 3, 5 };
	std::vector<size_t> serial(256), split(256);

	for (size_t i = 0; i < 256; i++) gm7_bayes_sample(&k, w, 3, i, &serial[i]);
	for (int worker = 0; worker < 4; worker++)
		for (size_t i = worker; i < 256; i += 4)
			gm7_bayes_sample(&k, w, 3, i, &split[i]);

	EXPECT_EQ(serial, split);
}

TEST(Bayes, DistributionIsSane)
{
	GM7_BAYES_KEY k = make_key();
	const uint32_t w[2] = { 1, 3 };
	int counts[2] = { 0, 0 };

	for (size_t i = 0; i < 20000; i++) {
		size_t pick = 0;
		ASSERT_EQ(gm7_bayes_sample(&k, w, 2, i, &pick), 1);
		ASSERT_LT(pick, 2u);
		counts[pick]++;
	}

	double ratio = static_cast<double>(counts[0]) / 20000.0;
	EXPECT_NEAR(ratio, 0.25, 0.02);
}

TEST(Bayes, ZeroWeightsRejected)
{
	GM7_BAYES_KEY k = make_key();
	const uint32_t w[2] = { 0, 0 };
	size_t pick = 0;
	EXPECT_EQ(gm7_bayes_sample(&k, w, 2, 0, &pick), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
}

TEST(Bayes, PosteriorUpdateIsIdempotent)
{
	GM7_BAYES_POST p;
	ASSERT_EQ(gm7_bayes_post_init(&p, 1000, 1000), 1);

	int applied = 0;
	ASSERT_EQ(gm7_bayes_observe(&p, 77, 1, &applied), 1);
	EXPECT_EQ(applied, 1);
	int mean_once = gm7_bayes_mean_milli(&p);

	ASSERT_EQ(gm7_bayes_observe(&p, 77, 1, &applied), 1);
	EXPECT_EQ(applied, 0);
	EXPECT_EQ(gm7_bayes_mean_milli(&p), mean_once);
	EXPECT_EQ(p.alpha_milli, 2000u);
	EXPECT_EQ(p.skipped, 1u);

	// a new evidence id does update
	ASSERT_EQ(gm7_bayes_observe(&p, 78, 0, &applied), 1);
	EXPECT_EQ(applied, 1);
	EXPECT_EQ(p.beta_milli, 2000u);
}

TEST(Bayes, MeanAndEss)
{
	GM7_BAYES_POST p;
	ASSERT_EQ(gm7_bayes_post_init(&p, 3000, 1000), 1);
	EXPECT_EQ(gm7_bayes_mean_milli(&p), 750);
	EXPECT_EQ(gm7_bayes_ess_milli(&p), 4000);

	EXPECT_EQ(gm7_bayes_post_init(&p, 0, 1000), 0);
}

TEST(Bayes, ConvergenceTowardsTruth)
{
	// deterministic pseudo-observations: 70% successes, and the posterior mean
	// must land near 0.7 -- with no floating point in the update path
	GM7_BAYES_KEY k = make_key();
	GM7_BAYES_POST p;
	ASSERT_EQ(gm7_bayes_post_init(&p, 1000, 1000), 1);

	for (uint64_t i = 0; i < 5000; i++) {
		uint64_t r = 0;
		gm7_bayes_rng(&k, i, &r);
		int success = (r % 100) < 70;
		int applied = 0;
		ASSERT_EQ(gm7_bayes_observe(&p, i, success, &applied), 1);
		ASSERT_EQ(applied, 1);
	}

	EXPECT_NEAR(gm7_bayes_mean_milli(&p), 700, 30);
}
