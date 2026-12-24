// Topology: genus, boundary, non-manifold and orientation defects.
#include <gtest/gtest.h>

#include <memory>

#include <gmssl/topo/gm7_topo.h>

static std::unique_ptr<GM7_TOPO_MESH> new_mesh(size_t nverts)
{
	auto m = std::unique_ptr<GM7_TOPO_MESH>(new GM7_TOPO_MESH());
	gm7_topo_clear(m.get(), nverts);
	return m;
}

TEST(Topo, Tetrahedron)
{
	auto m = new_mesh(4);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 2, 1), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 3), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 1, 2, 3), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 3, 2), 1);

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);

	EXPECT_EQ(rep.verts, 4);
	EXPECT_EQ(rep.edges, 6);
	EXPECT_EQ(rep.faces, 4);
	EXPECT_EQ(rep.euler, 2);
	EXPECT_EQ(rep.components, 1);
	EXPECT_EQ(rep.closed, 1);
	EXPECT_EQ(rep.orientable, 1);
	EXPECT_EQ(rep.genus, 0);
	EXPECT_EQ(rep.nonmanifold_edges, 0);
	EXPECT_EQ(rep.boundary_loops, 0);
	EXPECT_EQ(gm7_topo_validate(m.get(), nullptr), 1);
}

TEST(Topo, TorusHasGenusOne)
{
	auto m = new_mesh(64);
	ASSERT_EQ(gm7_topo_add_torus(m.get(), 8, 8, nullptr), 1);

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);

	EXPECT_EQ(rep.verts, 64);
	EXPECT_EQ(rep.faces, 128);
	EXPECT_EQ(rep.edges, 192);
	EXPECT_EQ(rep.euler, 0);
	EXPECT_EQ(rep.genus, 1);
	EXPECT_EQ(rep.closed, 1);
	EXPECT_EQ(rep.components, 1);
	EXPECT_EQ(gm7_topo_validate(m.get(), nullptr), 1);
}

TEST(Topo, OpenQuadIsADisk)
{
	auto m = new_mesh(4);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 2), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 2, 3), 1);

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);

	EXPECT_EQ(rep.euler, 1);
	EXPECT_EQ(rep.closed, 0);
	EXPECT_EQ(rep.boundary_loops, 1);
	EXPECT_EQ(rep.genus, -1);
}

TEST(Topo, NonManifoldEdgeRejected)
{
	auto m = new_mesh(8);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 2), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 1, 0, 3), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 4), 1);	// third face on edge 0-1

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);
	EXPECT_EQ(rep.nonmanifold_edges, 1);
	EXPECT_EQ(rep.orientable, 0);
	EXPECT_EQ(gm7_topo_validate(m.get(), &rep), 0);
	EXPECT_EQ(gm7_errno(), GM7_ESTATE);
}

TEST(Topo, OrientationConflictDetected)
{
	auto m = new_mesh(6);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 2), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 3), 1);	// same direction on 0-1

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);
	EXPECT_EQ(rep.inconsistent_edges, 1);
	EXPECT_EQ(rep.orientable, 0);
	EXPECT_EQ(gm7_topo_validate(m.get(), &rep), 0);
}

TEST(Topo, DegenerateFaceDetected)
{
	auto m = new_mesh(4);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 2), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 2, 2, 3), 1);

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);
	EXPECT_EQ(rep.degenerate_faces, 1);
	EXPECT_EQ(gm7_topo_validate(m.get(), nullptr), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
}

TEST(Topo, OutOfRangeRejected)
{
	auto m = new_mesh(3);
	EXPECT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 3), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);

	// forge an out-of-range index behind the API's back
	m->ntris = 1;
	m->tri[0][0] = 0;
	m->tri[0][1] = 1;
	m->tri[0][2] = 99;

	GM7_TOPO_REPORT rep;
	EXPECT_EQ(gm7_topo_analyze(m.get(), &rep), 0);
	EXPECT_EQ(gm7_errno(), GM7_ERANGE);
}

TEST(Topo, EmptyMeshRejected)
{
	auto m = new_mesh(4);
	GM7_TOPO_REPORT rep;
	EXPECT_EQ(gm7_topo_analyze(m.get(), &rep), 0);
	EXPECT_EQ(gm7_errno(), GM7_EINVAL);
}

TEST(Topo, TwoComponents)
{
	auto m = new_mesh(8);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 0, 1, 2), 1);
	ASSERT_EQ(gm7_topo_add_tri(m.get(), 3, 4, 5), 1);

	GM7_TOPO_REPORT rep;
	ASSERT_EQ(gm7_topo_analyze(m.get(), &rep), 1);
	EXPECT_EQ(rep.components, 2);
	EXPECT_EQ(rep.boundary_loops, 2);
}
