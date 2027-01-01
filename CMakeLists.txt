# FEMultiFrontal: standalone C++20 multifrontal sparse direct solver
#
#   cmake -B build && cmake --build build -j
#   ctest --test-dir build --output-on-failure
#
# The solver is the static library FEMultiFrontal::femultifrontal. In another
# CMake project it can be added with FetchContent or add_subdirectory. Then only
# the library is built, and no setting of that project is changed. Its headers
# are in include/femf, for example #include <femf/solver.h>.
#
# An installed version is found with find_package(FEMultiFrontal):
#
#   cmake --install build --prefix <folder>
cmake_minimum_required(VERSION 3.21)
project(FEMultiFrontal VERSION 0.1.0 LANGUAGES CXX)

if(PROJECT_IS_TOP_LEVEL AND NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

option(FEMULTIFRONTAL_NATIVE "Use all instructions of this CPU. Switch off if the library runs on other computers" ON)
option(FEMULTIFRONTAL_OPENMP "Use several threads with OpenMP" ON)
option(FEMULTIFRONTAL_LINK_OPENMP "Link the OpenMP runtime of the compiler. Switch off if the parent project links another one, such as libiomp5" ON)
option(FEMULTIFRONTAL_EIGEN "Provide FEMultiFrontal::eigen for <femf/eigen.h>" OFF)
option(FEMULTIFRONTAL_BUILD_MFSOLVE "Build the program mfsolve" ${PROJECT_IS_TOP_LEVEL})
option(FEMULTIFRONTAL_BUILD_TESTS "Build the tests" ${PROJECT_IS_TOP_LEVEL})
option(FEMULTIFRONTAL_INSTALL "Create the install target" ${PROJECT_IS_TOP_LEVEL})

include(CheckCXXCompilerFlag)
include(CMakePackageConfigHelpers)
include(GNUInstallDirs)

# Flags of the solver itself. They come after CMAKE_CXX_FLAGS, so flags from the
# environment, for example set by conda, do not replace them.
add_library(femultifrontal_flags INTERFACE)
target_compile_features(femultifrontal_flags INTERFACE cxx_std_20)
if(MSVC)
    target_compile_options(femultifrontal_flags INTERFACE /W3 /EHsc)
else()
    target_compile_options(femultifrontal_flags INTERFACE
        -Wall -Wextra -Wpedantic $<$<NOT:$<CONFIG:Debug>>:-O3>)
    if(FEMULTIFRONTAL_NATIVE)
        foreach(flag IN ITEMS -march=native -mtune=native)
            string(MAKE_C_IDENTIFIER "FEMULTIFRONTAL_HAS${flag}" supported)
            check_cxx_compiler_flag(${flag} ${supported})
            if(${supported})
                target_compile_options(femultifrontal_flags INTERFACE ${flag})
            endif()
        endforeach()
    endif()
endif()

# The program and the tests always need the runtime, also if the library leaves
# it to the parent project
add_library(femultifrontal_openmp INTERFACE)
if(FEMULTIFRONTAL_OPENMP)
    find_package(OpenMP REQUIRED COMPONENTS CXX)
    target_compile_options(femultifrontal_flags INTERFACE ${OpenMP_CXX_FLAGS})
    target_link_libraries(femultifrontal_openmp INTERFACE OpenMP::OpenMP_CXX)
elseif(NOT MSVC)
    target_compile_options(femultifrontal_flags INTERFACE
        -Wno-unknown-pragmas -Wno-unused-parameter -Wno-unused-variable)
endif()

file(GLOB FEMULTIFRONTAL_SOURCES CONFIGURE_DEPENDS
    src/analysis/*.cpp src/analysis/ordering/*.cpp src/kernel/*/*.cpp src/solve/*.cpp src/solve/*/*.cpp src/support/*.cpp)
add_library(femultifrontal STATIC ${FEMULTIFRONTAL_SOURCES})
add_library(FEMultiFrontal::femultifrontal ALIAS femultifrontal)
target_compile_features(femultifrontal PUBLIC cxx_std_20)
target_include_directories(femultifrontal
    PUBLIC $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include> $<INSTALL_INTERFACE:${CMAKE_INSTALL_INCLUDEDIR}>
    PRIVATE src)
target_link_libraries(femultifrontal PRIVATE $<BUILD_INTERFACE:femultifrontal_flags>)
set(FEMULTIFRONTAL_NEEDS_OPENMP OFF)
if(FEMULTIFRONTAL_OPENMP AND FEMULTIFRONTAL_LINK_OPENMP)
    set(FEMULTIFRONTAL_NEEDS_OPENMP ON)
    target_link_libraries(femultifrontal PUBLIC OpenMP::OpenMP_CXX)
endif()

if(FEMULTIFRONTAL_EIGEN)
    find_package(Eigen3 REQUIRED NO_MODULE)
    add_library(femultifrontal_eigen INTERFACE)
    add_library(FEMultiFrontal::eigen ALIAS femultifrontal_eigen)
    set_target_properties(femultifrontal_eigen PROPERTIES EXPORT_NAME eigen)
    target_link_libraries(femultifrontal_eigen INTERFACE femultifrontal Eigen3::Eigen)
endif()

if(FEMULTIFRONTAL_INSTALL)
    set(FEMULTIFRONTAL_TARGETS femultifrontal)
    if(FEMULTIFRONTAL_EIGEN)
        list(APPEND FEMULTIFRONTAL_TARGETS femultifrontal_eigen)
    endif()
    set(FEMULTIFRONTAL_CMAKE_DIR ${CMAKE_INSTALL_LIBDIR}/cmake/FEMultiFrontal)
    install(TARGETS ${FEMULTIFRONTAL_TARGETS} EXPORT FEMultiFrontalTargets
        ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR})
    install(DIRECTORY include/femf DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(EXPORT FEMultiFrontalTargets NAMESPACE FEMultiFrontal:: DESTINATION ${FEMULTIFRONTAL_CMAKE_DIR})
    configure_package_config_file(cmake/FEMultiFrontalConfig.cmake.in
        ${CMAKE_CURRENT_BINARY_DIR}/FEMultiFrontalConfig.cmake INSTALL_DESTINATION ${FEMULTIFRONTAL_CMAKE_DIR})
    write_basic_package_version_file(${CMAKE_CURRENT_BINARY_DIR}/FEMultiFrontalConfigVersion.cmake
        COMPATIBILITY SameMinorVersion)
    install(FILES ${CMAKE_CURRENT_BINARY_DIR}/FEMultiFrontalConfig.cmake
        ${CMAKE_CURRENT_BINARY_DIR}/FEMultiFrontalConfigVersion.cmake DESTINATION ${FEMULTIFRONTAL_CMAKE_DIR})
endif()

if(FEMULTIFRONTAL_BUILD_MFSOLVE)
    file(GLOB MFSOLVE_SOURCES CONFIGURE_DEPENDS src/cli/*.cpp)
    add_executable(mfsolve ${MFSOLVE_SOURCES})
    target_include_directories(mfsolve PRIVATE src)
    target_link_libraries(mfsolve PRIVATE femultifrontal femultifrontal_flags femultifrontal_openmp)
endif()

if(FEMULTIFRONTAL_BUILD_TESTS)
    enable_testing()
    file(GLOB TEST_SOURCES CONFIGURE_DEPENDS tests/*.cpp)
    if(NOT FEMULTIFRONTAL_EIGEN)
        list(FILTER TEST_SOURCES EXCLUDE REGEX "/eigen\\.cpp$")
    endif()
    foreach(source IN LISTS TEST_SOURCES)
        get_filename_component(name ${source} NAME_WE)
        add_executable(test_${name} ${source})
        target_include_directories(test_${name} PRIVATE src)
        target_link_libraries(test_${name} PRIVATE femultifrontal femultifrontal_flags femultifrontal_openmp)
        add_test(NAME ${name} COMMAND test_${name} WORKING_DIRECTORY ${PROJECT_SOURCE_DIR})
    endforeach()
    if(FEMULTIFRONTAL_EIGEN)
        target_link_libraries(test_eigen PRIVATE femultifrontal_eigen)
    endif()
endif()
