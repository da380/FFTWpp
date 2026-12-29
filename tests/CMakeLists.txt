include(FetchContent)
FetchContent_Declare(
  googletest
  GIT_REPOSITORY https://github.com/google/googletest.git
  GIT_TAG v1.17.0
  FIND_PACKAGE_ARGS NAMES GTest)
set(gtest_force_shared_crt
    ON
    CACHE BOOL "" FORCE)
set(INSTALL_GTEST OFF)
FetchContent_MakeAvailable(googletest)

if(NOT TARGET GTest::gtest)
  add_library(GTest::gtest ALIAS gtest)
endif()

# The suite transforms in every precision, so it is built where all three of
# FFTW's libraries are linked.
if(Float IN_LIST FFTWPP_FFTW_COMPONENTS AND LongDouble IN_LIST FFTWPP_FFTW_COMPONENTS)
  add_executable(
    fftwpp_tests
    OdrInclude.cpp
    TestMain.cpp
    TestOptions.cpp
    TestGuru.cpp
    TestSafety.cpp
    TestTransforms.cpp
    Tests.cpp)
  target_link_libraries(fftwpp_tests PRIVATE FFTWpp::FFTWpp GTest::gtest
                                             FFTWppWarnings)

  include(GoogleTest)
  # PRE_TEST defers discovery from build time to test time. Besides being the
  # right thing when cross-compiling, it keeps the sanitizer builds working:
  # a build-time discovery run is not covered by whatever wrapper the test
  # driver is invoked under.
  gtest_discover_tests(fftwpp_tests DISCOVERY_MODE PRE_TEST)
else()
  message(STATUS "FFTWpp: the test suite needs FFTW in single and long double "
                 "precision too; without them only the refusal of a missing "
                 "precision is tested")
endif()

# A precision that is not linked is refused where it is compiled. Each of the
# two sources below transforms in one optional precision; compiled as a build
# that does not link it would compile them (the target's declaration without
# its FFTWPP_HAS_ definition) they must stop with the message that names the
# option, and with the definition they must compile.
if(CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  set(_fftwpp_check
      ${CMAKE_CXX_COMPILER} -std=c++20 -fsyntax-only -DFFTWPP_PRECISIONS_DECLARED
      "-I$<JOIN:$<TARGET_PROPERTY:FFTWpp,INTERFACE_INCLUDE_DIRECTORIES>,$<SEMICOLON>-I>"
      "-I$<JOIN:$<TARGET_PROPERTY:NumericConcepts::NumericConcepts,INTERFACE_INCLUDE_DIRECTORIES>,$<SEMICOLON>-I>"
      "-I${FFTW_INCLUDES}")
  foreach(_case IN ITEMS "Float|FFTWPP_HAS_FLOAT|single" "LongDouble|FFTWPP_HAS_LONG_DOUBLE|long double")
    string(REPLACE "|" ";" _case "${_case}")
    list(GET _case 0 _name)
    list(GET _case 1 _definition)
    list(GET _case 2 _words)
    add_test(NAME Precision.${_name}NotLinkedIsRefused
             COMMAND ${_fftwpp_check} ${CMAKE_CURRENT_SOURCE_DIR}/Precision${_name}.cpp
             COMMAND_EXPAND_LISTS)
    set_tests_properties(Precision.${_name}NotLinkedIsRefused PROPERTIES
      PASS_REGULAR_EXPRESSION "FFTW in ${_words} precision is not linked")
    add_test(NAME Precision.${_name}LinkedCompiles
             COMMAND ${_fftwpp_check} -D${_definition} ${CMAKE_CURRENT_SOURCE_DIR}/Precision${_name}.cpp
             COMMAND_EXPAND_LISTS)
  endforeach()
endif()
