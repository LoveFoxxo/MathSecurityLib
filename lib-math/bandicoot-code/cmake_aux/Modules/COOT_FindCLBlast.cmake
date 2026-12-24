# - Find the CLBlast library and includes
# This module defines
#  CLBLAST_LIBRARIES, the libraries needed to use CLBlast
#  CLBLAST_INCLUDE_DIRS, any include directories needed to include CLBlast
#  CLBLAST_FOUND, If false, do not try to use CLBlast

if(DEFINED ENV{CLBLAST_ROOT} AND NOT DEFINED CLBLAST_ROOT)
  set(CLBLAST_ROOT $ENV{CLBLAST_ROOT})
endif()

find_path(CLBLAST_INCLUDE_DIRS
  NAMES clblast_c.h
  HINTS ${CLBLAST_ROOT}
  PATH_SUFFIXES include include/x86_64 include/x64
  DOC "clblast_c.h main include header")

find_library(CLBLAST_LIBRARIES
  NAMES clblast
  HINTS ${CLBLAST_ROOT}
  PATH_SUFFIXES lib lib64 lib/x86_64 lib/x64 lib/x86 lib/import lib64/import lib/Win32
  DOC "CLBlast library")

if(CLBLAST_LIBRARIES AND CLBLAST_INCLUDE_DIRS)
  set(CLBLAST_FOUND "YES")
else()
  set(CLBLAST_FOUND "NO")
endif()

if(CLBLAST_FOUND)
  if(NOT CLBLAST_FIND_QUIETLY)
    message(STATUS "Found CLBlast: ${CLBLAST_LIBRARIES}")
  endif()
else()
  if(CLBLAST_FIND_REQUIRED)
    message(FATAL_ERROR "Could not find CLBlast!")
  endif()
endif()
