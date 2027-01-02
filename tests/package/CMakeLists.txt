# Uses an installed FEMultiFrontal like another project does:
#   cmake -S tests/package -B <folder> -DCMAKE_PREFIX_PATH=<install folder>
cmake_minimum_required(VERSION 3.21)
project(FEMultiFrontalPackageTest LANGUAGES CXX)
find_package(FEMultiFrontal 0.1 REQUIRED)
add_executable(package_test main.cpp)
target_link_libraries(package_test PRIVATE FEMultiFrontal::femultifrontal)
if(TARGET FEMultiFrontal::eigen)
    target_link_libraries(package_test PRIVATE FEMultiFrontal::eigen)
    target_compile_definitions(package_test PRIVATE WITH_EIGEN)
endif()
