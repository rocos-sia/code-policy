cmake_minimum_required(VERSION 3.16)
project(pin_ik_py LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_POSITION_INDEPENDENT_CODE ON)

find_package(pybind11 CONFIG REQUIRED)
find_package(pinocchio REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(NLopt REQUIRED)
find_package(Threads REQUIRED)

set(PIN_IK_SRC_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../pin_ik" CACHE PATH "Path to pin_ik sources")
set(PIN_IK_BUILD_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../../build/pin_ik" CACHE PATH "Path to built pin_ik")

pybind11_add_module(pin_ik_py MODULE bindings.cpp)
target_include_directories(pin_ik_py PRIVATE "${PIN_IK_SRC_DIR}/include")
target_link_directories(pin_ik_py PRIVATE "${PIN_IK_BUILD_DIR}")
target_link_libraries(pin_ik_py PRIVATE
  pin_ik
  Eigen3::Eigen
  pinocchio::pinocchio
  ${NLOPT_LIBRARIES}
  Threads::Threads
)
set_target_properties(pin_ik_py PROPERTIES
  BUILD_RPATH "${PIN_IK_BUILD_DIR};/opt/openrobots/lib"
  INSTALL_RPATH "${PIN_IK_BUILD_DIR};/opt/openrobots/lib"
)
