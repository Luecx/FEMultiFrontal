# FEMultiFrontal: standalone C++20 multifrontal sparse direct solver
#
#   cmake -B build && cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# The solver is the static library FEMultiFrontal::femultifrontal. In another
# CMake project it can be added with FetchContent or add_subdirectory. Then only
# the library is built, and no setting of that project is changed. Its headers
# are in include/femf, for example #include <femf/factor.h>.
cmake_minimum_required(VERSION 3.21)
project(FEMultiFrontal LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FEMULTIFRONTAL_NATIVE "Use all instructions of this CPU" ON)
option(FEMULTIFRONTAL_LINK_OPENMP "Link the OpenMP runtime of the compiler. Switch off if the parent project links another one, such as libiomp5" ON)
option(FEMULTIFRONTAL_BUILD_MFSOLVE "Build the program mfsolve" ${PROJECT_IS_TOP_LEVEL})
option(FEMULTIFRONTAL_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})

find_package(OpenMP REQUIRED COMPONENTS CXX)

# Flags of the solver itself. They come after CMAKE_CXX_FLAGS, so flags from the
# environment, for example set by conda, do not replace them.
add_library(femultifrontal_flags INTERFACE)
target_compile_features(femultifrontal_flags INTERFACE cxx_std_20)
target_compile_options(femultifrontal_flags INTERFACE
    ${OpenMP_CXX_FLAGS} -Wall -Wextra -Wpedantic
    $<$<NOT:$<CONFIG:Debug>>:-O3>
    $<$<BOOL:${FEMULTIFRONTAL_NATIVE}>:-march=native -mtune=native>)

file(GLOB FEMULTIFRONTAL_SOURCES CONFIGURE_DEPENDS
    src/analysis/*.cpp src/analysis/ordering/*.cpp src/kernel/*/*.cpp src/solve/*.cpp src/solve/*/*.cpp src/support/*.cpp)
add_library(femultifrontal STATIC ${FEMULTIFRONTAL_SOURCES})
add_library(FEMultiFrontal::femultifrontal ALIAS femultifrontal)
target_compile_features(femultifrontal PUBLIC cxx_std_20)
target_include_directories(femultifrontal PUBLIC include PRIVATE src)
target_link_libraries(femultifrontal PRIVATE $<BUILD_INTERFACE:femultifrontal_flags>)
if(FEMULTIFRONTAL_LINK_OPENMP)
    target_link_libraries(femultifrontal PUBLIC OpenMP::OpenMP_CXX)
endif()

if(FEMULTIFRONTAL_BUILD_MFSOLVE)
    file(GLOB MFSOLVE_SOURCES CONFIGURE_DEPENDS src/cli/*.cpp)
    add_executable(mfsolve ${MFSOLVE_SOURCES})
    target_include_directories(mfsolve PRIVATE src)
    target_link_libraries(mfsolve PRIVATE femultifrontal femultifrontal_flags OpenMP::OpenMP_CXX)
endif()

if(FEMULTIFRONTAL_BUILD_TESTS)
    enable_testing()
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
    foreach(source IN LISTS TEST_SOURCES)
        get_filename_component(name ${source} NAME_WE)
        add_executable(test_${name} ${source})
        target_include_directories(test_${name} PRIVATE src)
        target_link_libraries(test_${name} PRIVATE femultifrontal femultifrontal_flags OpenMP::OpenMP_CXX)
        add_test(NAME ${name} COMMAND test_${name} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    endforeach()
endif()
