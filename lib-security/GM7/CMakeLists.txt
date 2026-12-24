cmake_minimum_required(VERSION 3.16)
project(GM7 VERSION 0.2.0 LANGUAGES C CXX)

option(BUILD_SHARED_LIBS "Build shared library" ON)
option(GM7_ENABLE_TESTS "Build GM7 tests" ON)
option(GM7_ENABLE_GTEST "Build the gtest suites" ON)
set(GM7_GTEST_PREFIX "T:/" CACHE PATH "Prefix where gtest was installed")

if(MSVC)
	add_compile_options(/utf-8)
	# the prebuilt gtest in ${GM7_GTEST_PREFIX} is /MT; keep one CRT across the
	# whole build so that the suites link without /NODEFAULTLIB games.
	if(GM7_ENABLE_GTEST)
		set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")
	endif()
endif()

set(GM7_SOURCES
	src/sm3.c
	src/sm4.c
	src/sm4_modes.c
	src/gf128.c
	src/ghash.c
	src/sm4_aead.c
	src/sm2_core.c
	src/sm2_z256.c
	src/sm2.c
	src/sm2_extra.c
	src/sm9_base.c
	src/tls_codec.c
	src/x509_core.c
	src/zuc.c
	src/version.c
	# --- next generation modules (additive, no legacy symbol touched) ---
	src/gm7_core.c
	src/legacy_table.c
	src/bignum.c
	src/litrans.c
	src/pqrsd.c
	src/bayes.c
	src/box.c
	src/topo.c
	src/harden.c
	# --- SM7 additive layer (threat-audit substrates, no legacy symbol touched) ---
	src/sm7_version.c
	src/sm7_qr.c
	src/sm7_brute.c
	src/sm7_perm.c
	src/sm7_couple.c
	src/sm7_ops.c
	src/sm7_cpx.c
	src/sm7_tensor.c
	src/sm7_poly.c
	# --- CloseSSL composed engine (GM7/SM7 primitives wired into one pipeline) ---
	src/cs7_guard.c
	src/cs7_engine.c
)

add_library(gmssl ${GM7_SOURCES})
target_include_directories(gmssl PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_definitions(gmssl PUBLIC ENABLE_SM4_CCM=1)
set_target_properties(gmssl PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
if(MSVC)
	target_compile_options(gmssl PRIVATE /W4)
	set_target_properties(gmssl PROPERTIES WINDOWS_EXPORT_ALL_SYMBOLS YES)
else()
	target_compile_options(gmssl PRIVATE -Wall -Wextra)
endif()

if(GM7_ENABLE_TESTS)
	enable_testing()
	add_executable(gm7_coretest tests/coretest.c)
	target_link_libraries(gm7_coretest PRIVATE gmssl)
	target_compile_definitions(gm7_coretest PRIVATE GM7_TEST_SLOW)
	set_target_properties(gm7_coretest PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
	if(MSVC)
		target_compile_options(gm7_coretest PRIVATE /W4)
	else()
		target_compile_options(gm7_coretest PRIVATE -Wall -Wextra)
	endif()
	add_test(NAME gm7_core COMMAND gm7_coretest)

	add_executable(gm7_aeadtest tests/aeadtest.c)
	target_link_libraries(gm7_aeadtest PRIVATE gmssl)
	set_target_properties(gm7_aeadtest PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
	add_test(NAME gm7_aead COMMAND gm7_aeadtest)

	add_executable(gm7_sm2test tests/sm2test.c)
	target_link_libraries(gm7_sm2test PRIVATE gmssl)
	set_target_properties(gm7_sm2test PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
	add_test(NAME gm7_sm2 COMMAND gm7_sm2test)

	add_executable(gm7_sm9tlstest tests/sm9tlstest.c)
	target_link_libraries(gm7_sm9tlstest PRIVATE gmssl)
	set_target_properties(gm7_sm9tlstest PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
	add_test(NAME gm7_sm9tls COMMAND gm7_sm9tlstest)

	add_executable(gm7_certtest tests/certtest.c)
	target_link_libraries(gm7_certtest PRIVATE gmssl)
	set_target_properties(gm7_certtest PROPERTIES C_STANDARD 99 C_STANDARD_REQUIRED YES C_EXTENSIONS NO)
	add_test(NAME gm7_cert COMMAND gm7_certtest)
endif()

if(GM7_ENABLE_TESTS AND GM7_ENABLE_GTEST)
	find_package(GTest CONFIG REQUIRED HINTS ${GM7_GTEST_PREFIX})

	# gtest_main is shipped with different runtime flavours; a two-line local
	# main keeps the suites independent of how gtest was built.
	add_library(gm7_gtest_main STATIC tests/gtest/gm7_gtest_main.cpp)
	target_link_libraries(gm7_gtest_main PUBLIC GTest::gtest)
	target_include_directories(gm7_gtest_main PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/tests/gtest)
	enable_testing()

	set(GM7_GTEST_SUITES
		gm7_abi
		gm7_bignum
		gm7_litrans
		gm7_pqrsd
		gm7_bayes
		gm7_box
		gm7_topo
		gm7_harden
		gm7_contract
		sm7_strength
		sm7_perm
		sm7_couple
		sm7_ops
		sm7_cpx
		sm7_tensor
		sm7_poly
		sm7_abi
		cs7_engine
	)

	foreach(suite IN LISTS GM7_GTEST_SUITES)
		add_executable(${suite} tests/gtest/${suite}.cpp)
		target_link_libraries(${suite} PRIVATE gmssl gm7_gtest_main)
		target_compile_features(${suite} PRIVATE cxx_std_17)
		if(MSVC)
			target_compile_options(${suite} PRIVATE /W4 /EHsc)
		else()
			target_compile_options(${suite} PRIVATE -Wall -Wextra)
		endif()
		add_test(NAME ${suite} COMMAND ${suite})
	endforeach()
endif()
