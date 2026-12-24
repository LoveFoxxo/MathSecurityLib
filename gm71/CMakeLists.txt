cmake_minimum_required(VERSION 3.20)
project(MathSecurity71 VERSION 1.0.0 LANGUAGES C CXX)

if(MSVC)
    # The portable SDK snapshot used on some网吧 machines omits optional GUI
    # import libraries such as gdi32.lib. GM7.1/SM7.1/NHU are console/system
    # libraries and only require the core Win32 API used by the legacy layer.
    set(CMAKE_C_STANDARD_LIBRARIES "kernel32.lib" CACHE STRING "C system libraries" FORCE)
    set(CMAKE_CXX_STANDARD_LIBRARIES "kernel32.lib" CACHE STRING "C++ system libraries" FORCE)
endif()

option(GM71_BUILD_SHARED "Build GM7.1/SM7.1/NHU as shared libraries" OFF)
option(GM71_ENABLE_CXX "Build and export the C++ convenience wrapper" ON)
option(GM71_ENABLE_TESTS "Build GM7.1/SM7.1/NHU unit tests" ON)
option(GM71_PROVIDE_RAND_BYTES "Provide missing legacy rand_bytes() implementation" ON)
option(GM71_INSTALL_SDK "Install bin/lib/include/share layout" ON)
set(GM71_GM7_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../lib-security/GM7"
    CACHE PATH "Existing GM7 source tree reused by GM7.1/SM7.1/NHU")
set(GM71_INSTALL_LAYOUT "FLAT" CACHE STRING "Install layout: FLAT or USR")
set_property(CACHE GM71_INSTALL_LAYOUT PROPERTY STRINGS FLAT USR)

if(MSVC)
    add_compile_options(/utf-8 /D_CRT_SECURE_NO_WARNINGS)
    set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>" CACHE STRING "" FORCE)
endif()

set(BUILD_SHARED_LIBS ${GM71_BUILD_SHARED} CACHE BOOL "Build shared libraries" FORCE)
set(GM7_ENABLE_TESTS OFF CACHE BOOL "Disable legacy GM7 tests during superbuild" FORCE)
set(GM7_ENABLE_GTEST OFF CACHE BOOL "Disable legacy GM7 gtest during superbuild" FORCE)

if(NOT EXISTS "${GM71_GM7_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "GM7 source tree not found: ${GM71_GM7_SOURCE_DIR}")
endif()

set(GM71_OUTPUT_BINDIR "${CMAKE_BINARY_DIR}/bin")
set(GM71_OUTPUT_LIBDIR "${CMAKE_BINARY_DIR}/lib")
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${GM71_OUTPUT_BINDIR}")
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY "${GM71_OUTPUT_LIBDIR}")
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY "${GM71_OUTPUT_LIBDIR}")

add_subdirectory("${GM71_GM7_SOURCE_DIR}" "${CMAKE_BINARY_DIR}/gm7-legacy" EXCLUDE_FROM_ALL)

if(GM71_PROVIDE_RAND_BYTES)
    target_sources(gmssl PRIVATE src/gm71_rand_compat.c)
endif()

add_library(gm71_math
    src/gm71_version.c
    src/gm71_ntt.c
)
target_include_directories(gm71_math PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(gm71_math PUBLIC gmssl)
target_compile_definitions(gm71_math PRIVATE GM71_BUILD_MATH)
target_compile_definitions(gm71_math PUBLIC
    $<$<BOOL:${GM71_BUILD_SHARED}>:GM71_SHARED>
)
set_target_properties(gm71_math PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME gm71_math
)
if(MSVC)
    target_compile_options(gm71_math PRIVATE /W4)
else()
    target_compile_options(gm71_math PRIVATE -Wall -Wextra)
endif()

if(GM71_ENABLE_CXX)
    target_sources(gm71_math PRIVATE src/gm71_cxx.cpp)
    target_compile_features(gm71_math PUBLIC cxx_std_17)
    if(MSVC)
        target_compile_options(gm71_math PRIVATE /EHsc)
    endif()
endif()

add_library(sm71_security src/sm71.c)
target_include_directories(sm71_security PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(sm71_security PUBLIC gm71_math)
target_compile_definitions(sm71_security PRIVATE SM71_BUILD_SECURITY)
target_compile_definitions(sm71_security PUBLIC
    $<$<BOOL:${GM71_BUILD_SHARED}>:GM71_SHARED>
)
set_target_properties(sm71_security PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME sm71_security
)
if(MSVC)
    target_compile_options(sm71_security PRIVATE /W4)
else()
    target_compile_options(sm71_security PRIVATE -Wall -Wextra)
endif()

add_library(nhu_core
    src/nhu.c
    src/nhu_random.c
)
target_include_directories(nhu_core PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}/include"
)
target_link_libraries(nhu_core PUBLIC gmssl)
target_compile_definitions(nhu_core PRIVATE NHU_BUILD_CORE)
target_compile_definitions(nhu_core PUBLIC
    $<$<BOOL:${GM71_BUILD_SHARED}>:GM71_SHARED>
)
set_target_properties(nhu_core PROPERTIES
    C_STANDARD 99
    C_STANDARD_REQUIRED YES
    C_EXTENSIONS NO
    C_VISIBILITY_PRESET hidden
    VISIBILITY_INLINES_HIDDEN ON
    POSITION_INDEPENDENT_CODE ON
    OUTPUT_NAME nhu_core
)
if(MSVC)
    target_compile_options(nhu_core PRIVATE /W4)
else()
    target_compile_options(nhu_core PRIVATE -Wall -Wextra)
endif()

if(GM71_ENABLE_TESTS)
    enable_testing()

    set(GM71_C_TESTS
        gm71_ntt_test:tests/test_gm71_ntt.c:gm71_math
        sm71_session_test:tests/test_sm71_session.c:sm71_security
        nhu_core_test:tests/test_nhu_core.c:nhu_core
    )

    foreach(entry IN LISTS GM71_C_TESTS)
        string(REPLACE ":" ";" parts "${entry}")
        list(GET parts 0 exe)
        list(GET parts 1 source)
        list(GET parts 2 dep)
        add_executable(${exe} ${source})
        target_link_libraries(${exe} PRIVATE ${dep})
        set_target_properties(${exe} PROPERTIES
            C_STANDARD 99
            C_STANDARD_REQUIRED YES
            C_EXTENSIONS NO
        )
        if(MSVC)
            target_compile_options(${exe} PRIVATE /W4)
        endif()
        add_test(NAME ${exe} COMMAND ${exe})
    endforeach()

    if(GM71_ENABLE_CXX)
        add_executable(gm71_cxx_test tests/test_gm71_cxx.cpp)
        target_link_libraries(gm71_cxx_test PRIVATE gm71_math)
        target_compile_features(gm71_cxx_test PRIVATE cxx_std_17)
        if(MSVC)
            target_compile_options(gm71_cxx_test PRIVATE /W4 /EHsc)
        endif()
        add_test(NAME gm71_cxx_test COMMAND gm71_cxx_test)
    endif()
endif()

if(GM71_INSTALL_SDK)
    if(GM71_INSTALL_LAYOUT STREQUAL "USR")
        set(GM71_INSTALL_BINDIR usr/bin)
        set(GM71_INSTALL_LIBDIR usr/lib)
        set(GM71_INSTALL_INCLUDEDIR usr/include)
        set(GM71_INSTALL_SHAREDIR usr/share/gm71)
    else()
        set(GM71_INSTALL_BINDIR bin)
        set(GM71_INSTALL_LIBDIR lib)
        set(GM71_INSTALL_INCLUDEDIR include)
        set(GM71_INSTALL_SHAREDIR share/gm71)
    endif()

    install(TARGETS gm71_math sm71_security nhu_core gmssl
        RUNTIME DESTINATION ${GM71_INSTALL_BINDIR}
        LIBRARY DESTINATION ${GM71_INSTALL_LIBDIR}
        ARCHIVE DESTINATION ${GM71_INSTALL_LIBDIR}
    )
    install(DIRECTORY include/ DESTINATION ${GM71_INSTALL_INCLUDEDIR})
    install(DIRECTORY "${GM71_GM7_SOURCE_DIR}/include/"
        DESTINATION ${GM71_INSTALL_INCLUDEDIR})
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/docs")
        install(DIRECTORY docs/ DESTINATION ${GM71_INSTALL_SHAREDIR})
    endif()
    if(EXISTS "${CMAKE_CURRENT_SOURCE_DIR}/README.md")
        install(FILES README.md DESTINATION ${GM71_INSTALL_SHAREDIR})
    endif()
endif()
