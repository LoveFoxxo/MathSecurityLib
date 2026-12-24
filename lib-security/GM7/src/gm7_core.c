#include <gmssl/gm7_core.h>

#if defined(_MSC_VER)
#define GM7_TLS __declspec(thread)
#elif defined(__GNUC__)
#define GM7_TLS __thread
#else
#define GM7_TLS
#endif

static GM7_TLS int gm7_errno_value = GM7_OK;

int gm7_errno(void)
{
	return gm7_errno_value;
}

void gm7_set_errno(int err)
{
	gm7_errno_value = err;
}

void gm7_errno_reset(void)
{
	gm7_errno_value = GM7_OK;
}

const char *gm7_strerror(int err)
{
	switch (err) {
	case GM7_OK:		return "ok";
	case GM7_EINVAL:	return "invalid argument";
	case GM7_ERANGE:	return "out of range";
	case GM7_EOVERFLOW:	return "arithmetic overflow";
	case GM7_EAUTH:		return "authentication failed";
	case GM7_ESTATE:	return "invalid state";
	case GM7_ENOMEM:	return "capacity exhausted";
	case GM7_ENOTSUP:	return "not supported";
	case GM7_ETAMPER:	return "integrity violation";
	default:		return "unknown error";
	}
}

const char *gm7_core_version(void)
{
	return "GM7 core 0.2.0";
}
