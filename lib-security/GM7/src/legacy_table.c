#include <gmssl/legacy/gm7_legacy.h>
#include <gmssl/gm7_core.h>
#include <string.h>

/*
 * Every legacy algorithm keeps its ABI; the third column names the module that
 * owns its hardening.  Nothing here implies the algorithm is safe forever --
 * "frozen" means "contract locked", "deprecated" means "no new deployments".
 */
static const GM7_LEGACY_ENTRY LEGACY[] = {
	{ "sm2",  "frozen",     "gmssl/harden/gm7_harden.h" },
	{ "sm3",  "frozen",     "gmssl/harden/gm7_harden.h" },
	{ "sm4",  "frozen",     "gmssl/harden/gm7_harden.h" },
	{ "zuc",  "frozen",     "gmssl/harden/gm7_harden.h" },
	{ "sm9",  "deprecated", "gmssl/pq/gm7_pqrsd.h" },
	{ "x509", "frozen",     "gmssl/harden/gm7_harden.h" },
	{ "tls",  "frozen",     "gmssl/harden/gm7_harden.h" },
};

size_t gm7_legacy_count(void)
{
	return sizeof(LEGACY) / sizeof(LEGACY[0]);
}

const GM7_LEGACY_ENTRY *gm7_legacy_entry(size_t index)
{
	if (index >= gm7_legacy_count()) { gm7_set_errno(GM7_ERANGE); return NULL; }
	return &LEGACY[index];
}

const GM7_LEGACY_ENTRY *gm7_legacy_lookup(const char *name)
{
	size_t i;

	if (!name) { gm7_set_errno(GM7_EINVAL); return NULL; }
	for (i = 0; i < gm7_legacy_count(); i++)
		if (strcmp(LEGACY[i].name, name) == 0)
			return &LEGACY[i];
	gm7_set_errno(GM7_EINVAL);
	return NULL;
}

int gm7_legacy_is_frozen(const char *name)
{
	const GM7_LEGACY_ENTRY *e = gm7_legacy_lookup(name);
	if (!e) return 0;
	return strcmp(e->status, "frozen") == 0;
}
