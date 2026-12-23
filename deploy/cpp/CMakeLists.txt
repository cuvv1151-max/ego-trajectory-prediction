# The planner as a program and as a shared library. ONNX Runtime is opened at run time, so only its headers are needed.
cmake_minimum_required(VERSION 3.16)
project(ego_planner LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(core STATIC planner.cpp)
target_include_directories(core PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_include_directories(core SYSTEM PRIVATE third_party/onnxruntime)
target_link_libraries(core PUBLIC ${CMAKE_DL_LIBS})
if(MSVC)
  target_compile_options(core PUBLIC /W3 /utf-8)
else()
  target_compile_options(core PUBLIC -Wall -Wextra)
endif()

add_library(ego_planner_c SHARED c_api.cpp)
set_target_properties(ego_planner_c PROPERTIES OUTPUT_NAME ego_planner)
target_link_libraries(ego_planner_c PRIVATE core)

add_executable(ego_planner main.cpp)
target_link_libraries(ego_planner PRIVATE core)

add_executable(core_test core_test.cpp)
target_link_libraries(core_test PRIVATE core)
enable_testing()
add_test(NAME core COMMAND core_test)
