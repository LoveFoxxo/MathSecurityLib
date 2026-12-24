/*
 *  gmssl/topo/gm7_topo.h -- malformed topology detector.
 *
 *  Before any geometry/signature/protocol work trusts a mesh, the mesh has to
 *  be a mesh.  This module answers, exactly:
 *
 *    - is every index in range, is every face non-degenerate;
 *    - is there an edge used by more than two faces (non-manifold);
 *    - do two faces disagree on the direction of a shared edge (Orientation
 *      flip / Möbius-like defect);
 *    - how many connected components, how many boundary loops;
 *    - Euler characteristic and genus (only reported when well defined).
 *
 *  It never "repairs" silently: a defective mesh is rejected with GM7_EINVAL /
 *  GM7_ESTATE and the defect is named in the report.
 */

#ifndef GM7_TOPO_H
#define GM7_TOPO_H

#include <stdint.h>
#include <stddef.h>
#include <gmssl/gm7_core.h>

#ifdef __cplusplus
extern "C" {
#endif


#define GM7_TOPO_MAX_VERTS	4096
#define GM7_TOPO_MAX_TRIS	8192

typedef struct {
	size_t nverts;
	size_t ntris;
	uint32_t tri[GM7_TOPO_MAX_TRIS][3];
} GM7_TOPO_MESH;

typedef struct {
	int verts;		/* referenced vertices */
	int edges;		/* unique undirected edges */
	int faces;
	int euler;		/* V - E + F */
	int components;
	int boundary_loops;	/* -1: boundary is not 2-regular */
	int nonmanifold_edges;
	int inconsistent_edges;
	int degenerate_faces;
	int orientable;		/* 1 when no orientation conflict */
	int closed;		/* 1 when no boundary edge */
	int genus;		/* -1 when undefined */
} GM7_TOPO_REPORT;

int gm7_topo_clear(GM7_TOPO_MESH *m, size_t nverts);
int gm7_topo_add_tri(GM7_TOPO_MESH *m, uint32_t a, uint32_t b, uint32_t c);
int gm7_topo_add_torus(GM7_TOPO_MESH *m, int nu, int nv, int *base);
int gm7_topo_analyze(const GM7_TOPO_MESH *m, GM7_TOPO_REPORT *rep);
int gm7_topo_validate(const GM7_TOPO_MESH *m, GM7_TOPO_REPORT *rep);


#ifdef __cplusplus
}
#endif
#endif
