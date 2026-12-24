// Copyright 2026 Marcus Edel (http://www.kurg.org/)
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
// http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
// ------------------------------------------------------------------------



R"(
#version 450
#ifdef COOT_USE_INT64
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
#endif
#ifdef COOT_USE_INT8
#extension GL_EXT_shader_8bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
#endif
#ifdef COOT_USE_INT16
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_int16 : require
#endif

#define cx_float vec2
#define cx_double dvec2

#define COOT_PI 3.14159265358979323846
#define DBL_MAX 1.7976931348623157e308lf
#define DBL_MIN 2.2250738585072014e-308lf

// The GLSL pow() is undefined for negative bases.
#define pow coot_pow_vk

#define COOT_FN2(ARG1, ARG2) ARG1 ## ARG2
#define COOT_FN(ARG1, ARG2) COOT_FN2(ARG1, ARG2)
#define COOT_CONCAT(ARG1, ARG2) COOT_FN2(ARG1, ARG2)

#ifndef UWORD
#define UWORD uint64_t
#endif

// NOTE: TODO: support for FP64 should be detected at kernel compilation time
// and this typedef set accordingly
#define floatmax double
#define coot_to_floatmax coot_to_double

)"
