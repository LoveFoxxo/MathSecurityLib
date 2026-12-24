#include <gmssl/topo/gm7_topo.h>
#include <string.h>
#include <stdlib.h>

#define MAXE	(GM7_TOPO_MAX_TRIS * 3)

typedef struct {
	uint64_t key;		/* (min << 32) | max */
	uint32_t dir;		/* 1: min -> max, 0: max -> min */
} TOPO_EDGE;

static int uf_find(int *p, int x)
{
	while (p[x] != x) {
		p[x] = p[p[x]];
		x = p[x];
	}
	return x;
}

static void uf_union(int *p, int a, int b)
{
	int ra = uf_find(p, a), rb = uf_find(p, b);
	if (ra != rb) p[ra] = rb;
}

static int edge_cmp(const void *a, const void *b)
{
	const TOPO_EDGE *x = (const TOPO_EDGE *)a;
	const TOPO_EDGE *y = (const TOPO_EDGE *)b;
	if (x->key != y->key) return x->key < y->key ? -1 : 1;
	return 0;
}

int gm7_topo_clear(GM7_TOPO_MESH *m, size_t nverts)
{
	if (!m) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (nverts > GM7_TOPO_MAX_VERTS) { gm7_set_errno(GM7_ERANGE); return 0; }
	memset(m, 0, sizeof(*m));
	m->nverts = nverts;
	return 1;
}

int gm7_topo_add_tri(GM7_TOPO_MESH *m, uint32_t a, uint32_t b, uint32_t c)
{
	if (!m) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (m->ntris >= GM7_TOPO_MAX_TRIS) { gm7_set_errno(GM7_ENOMEM); return 0; }
	if (a >= m->nverts || b >= m->nverts || c >= m->nverts) {
		gm7_set_errno(GM7_ERANGE);
		return 0;
	}
	m->tri[m->ntris][0] = a;
	m->tri[m->ntris][1] = b;
	m->tri[m->ntris][2] = c;
	m->ntris++;
	return 1;
}

int gm7_topo_add_torus(GM7_TOPO_MESH *m, int nu, int nv, int *base)
{
	int i, j;

	if (!m || nu < 3 || nv < 3) { gm7_set_errno(GM7_EINVAL); return 0; }
	if ((size_t)nu * (size_t)nv + (base ? *base : 0) > GM7_TOPO_MAX_VERTS) {
		gm7_set_errno(GM7_ERANGE);
		return 0;
	}
	if ((size_t)nu * (size_t)nv * 2 + m->ntris > GM7_TOPO_MAX_TRIS) {
		gm7_set_errno(GM7_ENOMEM);
		return 0;
	}

	{
		int off = base ? *base : 0;
		for (i = 0; i < nu; i++) {
			for (j = 0; j < nv; j++) {
				uint32_t v00 = (uint32_t)(off + i * nv + j);
				uint32_t v10 = (uint32_t)(off + ((i + 1) % nu) * nv + j);
				uint32_t v11 = (uint32_t)(off + ((i + 1) % nu) * nv + (j + 1) % nv);
				uint32_t v01 = (uint32_t)(off + i * nv + (j + 1) % nv);
				if (!gm7_topo_add_tri(m, v00, v10, v11)) return 0;
				if (!gm7_topo_add_tri(m, v00, v11, v01)) return 0;
			}
		}
		if (base) *base = off + nu * nv;
	}
	return 1;
}

int gm7_topo_analyze(const GM7_TOPO_MESH *m, GM7_TOPO_REPORT *rep)
{
	static TOPO_EDGE e[MAXE];
	static int parent[GM7_TOPO_MAX_VERTS];
	static int seen[GM7_TOPO_MAX_VERTS];
	static int bdeg[GM7_TOPO_MAX_VERTS];
	int ntri, i;
	int ne = 0, boundary = 0, nonmanifold = 0, incons = 0, degenerate = 0;
	int nverts_used = 0, comps = 0, loops = 0, odd_boundary = 0;


	if (!m || !rep) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (m->nverts > GM7_TOPO_MAX_VERTS || m->ntris > GM7_TOPO_MAX_TRIS) {
		gm7_set_errno(GM7_ERANGE);
		return 0;
	}
	if (m->ntris == 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	memset(rep, 0, sizeof(*rep));
	ntri = (int)m->ntris;

	for (i = 0; i < (int)m->nverts; i++) { parent[i] = i; seen[i] = 0; bdeg[i] = 0; }

	for (i = 0; i < ntri; i++) {
		const uint32_t *t = m->tri[i];
		int a = (int)t[0], b = (int)t[1], c = (int)t[2];

		if (a >= (int)m->nverts || b >= (int)m->nverts || c >= (int)m->nverts) {
			gm7_set_errno(GM7_ERANGE);
			return 0;
		}
		if (a == b || b == c || a == c) { degenerate++; continue; }

		seen[a] = seen[b] = seen[c] = 1;

		{
			int d;
			for (d = 0; d < 3; d++) {
				int u = (int)m->tri[i][d], v = (int)m->tri[i][(d + 1) % 3];
				uint64_t lo = (uint64_t)(u < v ? u : v);
				uint64_t hi = (uint64_t)(u < v ? v : u);
				e[ne].key = (lo << 32) | hi;
				e[ne].dir = (u < v) ? 1u : 0u;
				ne++;
			}
		}
		uf_union(parent, a, b);
		uf_union(parent, b, c);
	}

	if (ne == 0) { gm7_set_errno(GM7_EINVAL); return 0; }

	qsort(e, (size_t)ne, sizeof(e[0]), edge_cmp);

	{
		int idx = 0;
		int edges = 0;
		while (idx < ne) {
			int j = idx + 1;
			int count = 1, dirsum = (int)e[idx].dir;
			uint64_t key = e[idx].key;

			while (j < ne && e[j].key == key) { count++; dirsum += (int)e[j].dir; j++; }
			edges++;

			if (count == 1) {
				boundary++;
				bdeg[(int)(key >> 32)]++;
				bdeg[(int)(key & 0xffffffffu)]++;
			} else if (count == 2) {
				if (dirsum == 0 || dirsum == 2) incons++;
			} else {
				nonmanifold++;
			}
			idx = j;
		}
		rep->edges = edges;
	}

	for (i = 0; i < (int)m->nverts; i++)
		if (seen[i]) nverts_used++;

	for (i = 0; i < (int)m->nverts; i++)
		if (seen[i] && uf_find(parent, i) == i) comps++;

	/* boundary loops: 2-regular boundary graph */
	{
		int any_b = 0;
		for (i = 0; i < (int)m->nverts; i++) {
			if (bdeg[i] == 0) continue;
			any_b = 1;
			if (bdeg[i] != 2) { odd_boundary = 1; break; }
		}
		if (!any_b) {
			loops = 0;
		} else if (odd_boundary) {
			loops = -1;
		} else {
			static int bp[GM7_TOPO_MAX_VERTS];
			int bne = 0;
			for (i = 0; i < (int)m->nverts; i++) bp[i] = i;
			{
				/* re-scan boundary edges and union their endpoints */
				int idx = 0;
				while (idx < ne) {
					int j = idx + 1;
					while (j < ne && e[j].key == e[idx].key) j++;
					if (j - idx == 1) {
						uf_union(bp, (int)(e[idx].key >> 32), (int)(e[idx].key & 0xffffffffu));
						bne++;
					}
					idx = j;
				}
			}
			if (bne == 0) loops = 0;
			else {
				int cnt = 0;
				for (i = 0; i < (int)m->nverts; i++)
					if (bdeg[i] && uf_find(bp, i) == i) cnt++;
				loops = cnt;
			}
		}
	}

	rep->verts = nverts_used;
	rep->faces = ntri - degenerate;
	rep->euler = rep->verts - rep->edges + rep->faces;
	rep->components = comps;
	rep->boundary_loops = loops;
	rep->nonmanifold_edges = nonmanifold;
	rep->inconsistent_edges = incons;
	rep->degenerate_faces = degenerate;
	rep->orientable = (incons == 0 && nonmanifold == 0) ? 1 : 0;
	rep->closed = (boundary == 0) ? 1 : 0;

	if (rep->closed && rep->orientable && rep->components == 1
		&& rep->degenerate_faces == 0 && ((2 - rep->euler) % 2) == 0) {
		rep->genus = (2 - rep->euler) / 2;
	} else {
		rep->genus = -1;
	}


	return 1;
}

int gm7_topo_validate(const GM7_TOPO_MESH *m, GM7_TOPO_REPORT *rep)
{
	GM7_TOPO_REPORT local;

	if (!rep) rep = &local;
	if (!gm7_topo_analyze(m, rep)) return 0;

	if (rep->degenerate_faces) { gm7_set_errno(GM7_EINVAL); return 0; }
	if (rep->nonmanifold_edges) { gm7_set_errno(GM7_ESTATE); return 0; }
	if (rep->inconsistent_edges) { gm7_set_errno(GM7_ESTATE); return 0; }
	return 1;
}
