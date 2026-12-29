cmake_minimum_required(VERSION 3.24)

project(
  FFTWpp
  VERSION 1.1.0
  DESCRIPTION "A modern C++ interface to the FFTW3 library"
  HOMEPAGE_URL "https://github.com/da380/FFTWpp"
  LANGUAGES CXX)

if(CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR)
  message(
    FATAL_ERROR
      "In-source builds are not allowed. Make a separate build directory and "
      "run CMake from there. You may need to remove CMakeCache.txt first.")
endif()

# True when FFTWpp is the top-level project rather than a dependency of one.
# Only then do we build examples and tests, or install anything by default.
if(CMAKE_SOURCE_DIR STREQUAL CMAKE_CURRENT_SOURCE_DIR)
  set(FFTWPP_IS_TOP_LEVEL ON)
else()
  set(FFTWPP_IS_TOP_LEVEL OFF)
endif()

if(FFTWPP_IS_TOP_LEVEL)
  set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_BINARY_DIR}/bin")
endif()

list(APPEND CMAKE_MODULE_PATH "${CMAKE_CURRENT_SOURCE_DIR}/cmake")

include(CMakeDependentOption)
include(GNUInstallDirs)

option(FFTWPP_BUILD_EXAMPLES "Build the FFTWpp examples"
       ${FFTWPP_IS_TOP_LEVEL})
option(FFTWPP_BUILD_TESTS "Build the FFTWpp tests" ${FFTWPP_IS_TOP_LEVEL})
option(FFTWPP_BUILD_DOCS "Build the Doxygen documentation" OFF)
option(FFTWPP_INSTALL "Generate FFTWpp's install and export rules"
       ${FFTWPP_IS_TOP_LEVEL})
option(FFTWPP_WARNINGS_AS_ERRORS
       "Treat compiler warnings in FFTWpp's own targets as errors" OFF)
option(FFTWPP_WITH_FFTW_THREADS
       "Link FFTW's threading libraries and enable FFTWpp's threading wrappers"
       OFF)
# (the option's earlier name, still taken)
if(DEFINED FFTWPP_USE_FFTW_THREADS)
  set(FFTWPP_WITH_FFTW_THREADS ${FFTWPP_USE_FFTW_THREADS})
endif()
set(FFTWPP_THREAD_BACKEND
    "Threads"
    CACHE STRING
          "Which FFTW threading libraries to link: Threads (pthreads) or OpenMP")
set_property(CACHE FFTWPP_THREAD_BACKEND PROPERTY STRINGS Threads OpenMP)

# Only the prefixed option names are read. The unprefixed BUILD_DOCS that used
# to be honoured here belongs to whichever project is consuming this one, so it
# switched on this project's documentation in every superbuild that set it.

# ---------------------------------------------------------------------------
# Dependencies
# ---------------------------------------------------------------------------

# FFTW in double precision is always needed. Single and long double precision
# are each ON (required), OFF (not linked) or AUTO (linked if found), so that
# a consumer need not have libraries it does not use. The target defines
# FFTWPP_HAS_FLOAT and FFTWPP_HAS_LONG_DOUBLE for those that are linked, and
# the headers refuse at compile time a transform in one that is not.
set(FFTWPP_WITH_FLOAT AUTO CACHE STRING
    "FFTW in single precision (AUTO, ON, OFF)")
set(FFTWPP_WITH_LONG_DOUBLE AUTO CACHE STRING
    "FFTW in long double precision (AUTO, ON, OFF)")
set_property(CACHE FFTWPP_WITH_FLOAT PROPERTY STRINGS AUTO ON OFF)
set_property(CACHE FFTWPP_WITH_LONG_DOUBLE PROPERTY STRINGS AUTO ON OFF)

set(_fftwpp_required Double)
set(_fftwpp_optional)
foreach(_precision Float LongDouble)
  if(_precision STREQUAL "Float")
    set(_asked "${FFTWPP_WITH_FLOAT}")
  else()
    set(_asked "${FFTWPP_WITH_LONG_DOUBLE}")
  endif()
  string(TOUPPER "${_asked}" _asked)
  if(_asked MATCHES "^(ON|1|TRUE|YES|Y)$")
    list(APPEND _fftwpp_required ${_precision})
  elseif(_asked STREQUAL "AUTO")
    list(APPEND _fftwpp_optional ${_precision})
  elseif(NOT _asked MATCHES "^(OFF|0|FALSE|NO|N)$")
    message(FATAL_ERROR
      "FFTWPP_WITH_FLOAT and FFTWPP_WITH_LONG_DOUBLE are each AUTO, ON or OFF.")
  endif()
endforeach()
if(FFTWPP_WITH_FFTW_THREADS)
  foreach(_precision IN LISTS _fftwpp_required)
    list(APPEND _fftwpp_required_threads ${_precision}${FFTWPP_THREAD_BACKEND})
  endforeach()
  foreach(_precision IN LISTS _fftwpp_optional)
    list(APPEND _fftwpp_optional_threads ${_precision}${FFTWPP_THREAD_BACKEND})
  endforeach()
  list(APPEND _fftwpp_required ${_fftwpp_required_threads})
  list(APPEND _fftwpp_optional ${_fftwpp_optional_threads})
endif()

find_package(FFTW REQUIRED COMPONENTS ${_fftwpp_required}
             OPTIONAL_COMPONENTS ${_fftwpp_optional})

# The components linked: those required, and those of the optional ones found.
set(FFTWPP_FFTW_COMPONENTS ${_fftwpp_required})
foreach(_component IN LISTS _fftwpp_optional)
  if(FFTW_${_component}_FOUND)
    list(APPEND FFTWPP_FFTW_COMPONENTS ${_component})
  endif()
endforeach()
message(STATUS "FFTWpp: FFTW components linked: ${FFTWPP_FFTW_COMPONENTS}")

# FIND_PACKAGE_ARGS makes FetchContent try find_package first, so an installed
# copy is used when one exists and only an absent dependency is downloaded.
# Without it every consumer re-downloads and rebuilds, and this project cannot
# be packaged.
#
# The revision fetched is a cache variable whose default is a fixed revision
# (a release's tag, or a commit), the one every library of the family names
# for it, so that a build can be made again and does not depend on which
# library declares the dependency first. It is a cache variable so that
# another can be given from outside:
# cmake -DFFTWPP_NUMERICCONCEPTS_TAG=<tag or commit>
set(FFTWPP_NUMERICCONCEPTS_TAG v1.1.0 CACHE STRING
    "The NumericConcepts revision to fetch if none is installed")
mark_as_advanced(FFTWPP_NUMERICCONCEPTS_TAG)
# A dependency fetched into this build installs itself only if its own switch
# is on; when this library is to be installed, so must it be, or the exported
# package would name one that is not there.
if(FFTWPP_INSTALL)
  set(NUMERICCONCEPTS_INSTALL ON CACHE BOOL "Install NumericConcepts alongside FFTWpp")
endif()
include(FetchContent)
FetchContent_Declare(
  NumericConcepts
  GIT_REPOSITORY https://github.com/da380/NumericConcepts.git
  GIT_TAG ${FFTWPP_NUMERICCONCEPTS_TAG}
  SYSTEM
  FIND_PACKAGE_ARGS NAMES NumericConcepts NO_CMAKE_PACKAGE_REGISTRY NO_CMAKE_SYSTEM_PACKAGE_REGISTRY)
FetchContent_MakeAvailable(NumericConcepts)
if(NOT TARGET NumericConcepts::NumericConcepts)
  add_library(NumericConcepts::NumericConcepts ALIAS NumericConcepts)
endif()

# ---------------------------------------------------------------------------
# The library
# ---------------------------------------------------------------------------

add_library(FFTWpp INTERFACE)
add_library(FFTWpp::FFTWpp ALIAS FFTWpp)

target_compile_features(FFTWpp INTERFACE cxx_std_20)

target_link_libraries(FFTWpp INTERFACE NumericConcepts::NumericConcepts)
foreach(_component IN LISTS FFTWPP_FFTW_COMPONENTS)
  target_link_libraries(FFTWpp INTERFACE FFTW::${_component})
endforeach()

if(FFTWPP_WITH_FFTW_THREADS)
  target_compile_definitions(FFTWpp INTERFACE FFTWPP_ENABLE_THREADS)
endif()
# The headers refuse a precision that is not linked (Core.h): the target
# says that it declares what is, and which of the two optional ones are.
target_compile_definitions(FFTWpp INTERFACE FFTWPP_PRECISIONS_DECLARED)
if(Float IN_LIST FFTWPP_FFTW_COMPONENTS)
  target_compile_definitions(FFTWpp INTERFACE FFTWPP_HAS_FLOAT)
endif()
if(LongDouble IN_LIST FFTWPP_FFTW_COMPONENTS)
  target_compile_definitions(FFTWpp INTERFACE FFTWPP_HAS_LONG_DOUBLE)
endif()

target_include_directories(
  FFTWpp INTERFACE $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}>
                   $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>)

# ---------------------------------------------------------------------------
# Install and export
# ---------------------------------------------------------------------------

if(FFTWPP_INSTALL)
  include(CMakePackageConfigHelpers)
  set(FFTWPP_CMAKE_INSTALL_DIR "${CMAKE_INSTALL_LIBDIR}/cmake/FFTWpp")

  install(TARGETS FFTWpp EXPORT FFTWppTargets)

  # The public headers are included as <FFTWpp/Ranges>, so the whole FFTWpp
  # directory goes to the include prefix as it stands.
  install(
    DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}/FFTWpp"
    DESTINATION "${CMAKE_INSTALL_INCLUDEDIR}"
    FILES_MATCHING
    PATTERN "*.h"
    PATTERN "Core"
    PATTERN "Ranges")

  install(
    EXPORT FFTWppTargets
    FILE FFTWppTargets.cmake
    NAMESPACE FFTWpp::
    DESTINATION "${FFTWPP_CMAKE_INSTALL_DIR}")

  # FFTW has no config file of its own on most systems, so the consumer needs
  # our find module to resolve the FFTW::* targets the export refers to.
  install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FindFFTW.cmake"
          DESTINATION "${FFTWPP_CMAKE_INSTALL_DIR}")

  set(FFTWPP_EXPORTED_FFTW_COMPONENTS "${FFTWPP_FFTW_COMPONENTS}")
  configure_package_config_file(
    "${CMAKE_CURRENT_SOURCE_DIR}/cmake/FFTWppConfig.cmake.in"
    "${CMAKE_CURRENT_BINARY_DIR}/FFTWppConfig.cmake"
    INSTALL_DESTINATION "${FFTWPP_CMAKE_INSTALL_DIR}")

  write_basic_package_version_file(
    "${CMAKE_CURRENT_BINARY_DIR}/FFTWppConfigVersion.cmake"
    VERSION ${PROJECT_VERSION}
    COMPATIBILITY SameMajorVersion
    ARCH_INDEPENDENT)

  install(FILES "${CMAKE_CURRENT_BINARY_DIR}/FFTWppConfig.cmake"
                "${CMAKE_CURRENT_BINARY_DIR}/FFTWppConfigVersion.cmake"
          DESTINATION "${FFTWPP_CMAKE_INSTALL_DIR}")
endif()

# ---------------------------------------------------------------------------
# Examples, tests and documentation
#
# Their targets are prefixed fftwpp_, so that none can collide with a target of
# a project that consumes this one (its own "doc" or "Tests", say); the example
# programs keep their plain names.
# ---------------------------------------------------------------------------

# Warning flags for FFTWpp's own executables. Deliberately not part of the
# FFTWpp interface target: a consumer chooses its own warning policy, and a
# header-only library has no business imposing one.
add_library(FFTWppWarnings INTERFACE)
if(MSVC)
  target_compile_options(FFTWppWarnings INTERFACE /W4
                         $<$<BOOL:${FFTWPP_WARNINGS_AS_ERRORS}>:/WX>)
else()
  target_compile_options(FFTWppWarnings INTERFACE -Wall -Wextra
                         $<$<BOOL:${FFTWPP_WARNINGS_AS_ERRORS}>:-Werror>)
endif()

if(FFTWPP_BUILD_TESTS)
  enable_testing()
endif()

if(FFTWPP_BUILD_EXAMPLES)
  add_subdirectory(examples)
endif()

if(FFTWPP_BUILD_TESTS)
  add_subdirectory(tests)
endif()

if(FFTWPP_BUILD_DOCS)
  find_package(Doxygen REQUIRED)
  set(DOXYGEN_OUTPUT_DIR "${CMAKE_CURRENT_BINARY_DIR}/doxygen")
  configure_file(Doxyfile.in "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile" @ONLY)
  add_custom_target(
    fftwpp_docs ALL
    COMMAND ${DOXYGEN_EXECUTABLE} "${CMAKE_CURRENT_BINARY_DIR}/Doxyfile"
    WORKING_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}"
    COMMENT "Generating API documentation with Doxygen"
    VERBATIM)
endif()
