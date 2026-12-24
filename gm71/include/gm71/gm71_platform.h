#ifndef GM71_PLATFORM_H
#define GM71_PLATFORM_H

/*
 * Explicit symbol visibility for GM7.1/SM7.1/NHU.
 *
 * Static builds export nothing special. Shared builds hide every symbol by
 * default; only declarations annotated with one of the *_API macros cross the
 * ABI boundary. This avoids Windows WINDOWS_EXPORT_ALL_SYMBOLS accidentally
 * publishing internal globals and third-party symbols.
 */

#if defined(GM71_SHARED)
#  if defined(_WIN32) || defined(__CYGWIN__)
#    define GM71_SYMBOL_EXPORT __declspec(dllexport)
#    define GM71_SYMBOL_IMPORT __declspec(dllimport)
#  elif defined(__GNUC__) && (__GNUC__ >= 4)
#    define GM71_SYMBOL_EXPORT __attribute__((visibility("default")))
#    define GM71_SYMBOL_IMPORT
#  else
#    define GM71_SYMBOL_EXPORT
#    define GM71_SYMBOL_IMPORT
#  endif
#else
#  define GM71_SYMBOL_EXPORT
#  define GM71_SYMBOL_IMPORT
#endif

#if defined(GM71_SHARED) && defined(GM71_BUILD_MATH)
#  define GM71_MATH_API GM71_SYMBOL_EXPORT
#elif defined(GM71_SHARED)
#  define GM71_MATH_API GM71_SYMBOL_IMPORT
#else
#  define GM71_MATH_API
#endif

#if defined(GM71_SHARED) && defined(SM71_BUILD_SECURITY)
#  define SM71_API GM71_SYMBOL_EXPORT
#elif defined(GM71_SHARED)
#  define SM71_API GM71_SYMBOL_IMPORT
#else
#  define SM71_API
#endif

#if defined(GM71_SHARED) && defined(NHU_BUILD_CORE)
#  define NHU_API GM71_SYMBOL_EXPORT
#elif defined(GM71_SHARED)
#  define NHU_API GM71_SYMBOL_IMPORT
#else
#  define NHU_API
#endif

#define GM71_VERSION_MAJOR 1
#define GM71_VERSION_MINOR 0
#define GM71_VERSION_PATCH 0

#endif /* GM71_PLATFORM_H */
