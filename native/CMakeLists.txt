cmake_minimum_required(VERSION 3.24)
project(polyphemus_mcp_native C CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

set(DEPS "${CMAKE_CURRENT_SOURCE_DIR}/deps")
set(OPENFHE_DIR "${DEPS}/openfhe" CACHE PATH "OpenFHE 1.6.1, static")
set(EXECUTORCH_DIR "${DEPS}/executorch" CACHE PATH "ExecuTorch 1.6.0")

list(APPEND CMAKE_PREFIX_PATH "${OPENFHE_DIR}" "${EXECUTORCH_DIR}")
find_package(OpenFHE CONFIG REQUIRED)
find_package(executorch CONFIG REQUIRED)
find_package(OpenMP REQUIRED)

add_executable(polyfhe polyfhe.cpp)
target_include_directories(polyfhe PRIVATE ${OpenFHE_INCLUDE} ${OpenFHE_INCLUDE}/third-party/include
                           ${OpenFHE_INCLUDE}/core ${OpenFHE_INCLUDE}/pke ${OpenFHE_INCLUDE}/binfhe)
target_link_libraries(polyfhe PRIVATE OPENFHEpke_static OPENFHEbinfhe_static OPENFHEcore_static
                      OpenMP::OpenMP_CXX)
separate_arguments(OPENFHE_FLAGS UNIX_COMMAND "${OpenFHE_CXX_FLAGS}")
list(REMOVE_ITEM OPENFHE_FLAGS -Werror)
target_compile_options(polyfhe PRIVATE ${OPENFHE_FLAGS})

add_executable(polyembed polyembed.cpp)
target_link_libraries(polyembed PRIVATE executorch extension_module_static extension_tensor
                      extension_data_loader)
target_link_libraries(polyembed PRIVATE xnnpack_backend portable_ops_lib)
