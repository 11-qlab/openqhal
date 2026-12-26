cmake_minimum_required(VERSION 3.16)
project(qhal_research CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

add_library(qhal_research INTERFACE)
target_include_directories(qhal_research INTERFACE include)
target_compile_options(qhal_research INTERFACE -Wall -Wextra)

string(TIMESTAMP QHAL_BUILD_TS "%Y-%m-%dT%H:%M:%SZ" UTC)

add_library(qhal_research_c STATIC src/research_c.cpp)
target_link_libraries(qhal_research_c PUBLIC qhal_research)

add_executable(qhal_research_cli src/main.cpp)
target_link_libraries(qhal_research_cli PRIVATE qhal_research)
target_compile_definitions(qhal_research_cli PRIVATE QHAL_BUILD="${QHAL_BUILD_TS}")

enable_testing()

add_executable(test_all tests/test_all.cpp)
target_link_libraries(test_all PRIVATE qhal_research)
target_include_directories(test_all PRIVATE tests)
add_test(NAME test_all COMMAND test_all)

add_executable(test_backend tests/test_backend.cpp)
target_link_libraries(test_backend PRIVATE qhal_research)
target_include_directories(test_backend PRIVATE tests)
add_test(NAME test_backend COMMAND test_backend)

add_executable(test_c_api tests/test_c_api.cpp src/research_c.cpp)
target_link_libraries(test_c_api PRIVATE qhal_research)
target_include_directories(test_c_api PRIVATE tests)
add_test(NAME test_c_api COMMAND test_c_api)

add_executable(test_calibration tests/test_calibration.cpp)
target_link_libraries(test_calibration PRIVATE qhal_research)
target_include_directories(test_calibration PRIVATE tests)
add_test(NAME test_calibration COMMAND test_calibration)

add_executable(test_circuit tests/test_circuit.cpp)
target_link_libraries(test_circuit PRIVATE qhal_research)
target_include_directories(test_circuit PRIVATE tests)
add_test(NAME test_circuit COMMAND test_circuit)

add_executable(test_cma tests/test_cma.cpp)
target_link_libraries(test_cma PRIVATE qhal_research)
target_include_directories(test_cma PRIVATE tests)
add_test(NAME test_cma COMMAND test_cma)

add_executable(test_framework tests/test_framework.cpp)
target_link_libraries(test_framework PRIVATE qhal_research)
target_include_directories(test_framework PRIVATE tests)
add_test(NAME test_framework COMMAND test_framework)

add_executable(test_manifest tests/test_manifest.cpp)
target_link_libraries(test_manifest PRIVATE qhal_research)
target_include_directories(test_manifest PRIVATE tests)
add_test(NAME test_manifest COMMAND test_manifest)

add_executable(test_matrix tests/test_matrix.cpp)
target_link_libraries(test_matrix PRIVATE qhal_research)
target_include_directories(test_matrix PRIVATE tests)
add_test(NAME test_matrix COMMAND test_matrix)

add_executable(test_pulse tests/test_pulse.cpp)
target_link_libraries(test_pulse PRIVATE qhal_research)
target_include_directories(test_pulse PRIVATE tests)
add_test(NAME test_pulse COMMAND test_pulse)

add_executable(test_qasm tests/test_qasm.cpp)
target_link_libraries(test_qasm PRIVATE qhal_research)
target_include_directories(test_qasm PRIVATE tests)
add_test(NAME test_qasm COMMAND test_qasm)

add_executable(test_qec tests/test_qec.cpp)
target_link_libraries(test_qec PRIVATE qhal_research)
target_include_directories(test_qec PRIVATE tests)
add_test(NAME test_qec COMMAND test_qec)

add_executable(test_sim tests/test_sim.cpp)
target_link_libraries(test_sim PRIVATE qhal_research)
target_include_directories(test_sim PRIVATE tests)
add_test(NAME test_sim COMMAND test_sim)

add_executable(test_surface tests/test_surface.cpp)
target_link_libraries(test_surface PRIVATE qhal_research)
target_include_directories(test_surface PRIVATE tests)
add_test(NAME test_surface COMMAND test_surface)

add_executable(test_transmon tests/test_transmon.cpp)
target_link_libraries(test_transmon PRIVATE qhal_research)
target_include_directories(test_transmon PRIVATE tests)
add_test(NAME test_transmon COMMAND test_transmon)

add_executable(test_transpile tests/test_transpile.cpp)
target_link_libraries(test_transpile PRIVATE qhal_research)
target_include_directories(test_transpile PRIVATE tests)
add_test(NAME test_transpile COMMAND test_transpile)

add_executable(test_two_qubit tests/test_two_qubit.cpp)
target_link_libraries(test_two_qubit PRIVATE qhal_research)
target_include_directories(test_two_qubit PRIVATE tests)
add_test(NAME test_two_qubit COMMAND test_two_qubit)

add_executable(test_discovery tests/test_discovery.cpp)
target_link_libraries(test_discovery PRIVATE qhal_research)
target_include_directories(test_discovery PRIVATE tests)
add_test(NAME test_discovery COMMAND test_discovery)

add_executable(test_rare_mechanism tests/test_rare_mechanism.cpp)
target_link_libraries(test_rare_mechanism PRIVATE qhal_research)
target_include_directories(test_rare_mechanism PRIVATE tests)
add_test(NAME test_rare_mechanism COMMAND test_rare_mechanism)

add_executable(test_coverage tests/test_coverage.cpp)
target_link_libraries(test_coverage PRIVATE qhal_research)
target_include_directories(test_coverage PRIVATE tests)
add_test(NAME test_coverage COMMAND test_coverage)

add_executable(test_layers tests/test_layers.cpp)
target_link_libraries(test_layers PRIVATE qhal_research)
target_include_directories(test_layers PRIVATE tests)
add_test(NAME test_layers COMMAND test_layers)

add_test(NAME cli_selftest COMMAND qhal_research_cli selftest)
add_test(NAME corpus COMMAND qhal_research_cli corpus ${CMAKE_CURRENT_SOURCE_DIR}/corpus)
add_test(NAME physics COMMAND qhal_research_cli physics ${CMAKE_CURRENT_SOURCE_DIR}/corpus_physics/physics_cases.json)
add_test(NAME qecphys COMMAND qhal_research_cli qecphys ${CMAKE_CURRENT_SOURCE_DIR}/corpus_qec/qec_cases.json)
add_test(NAME twoqphys COMMAND qhal_research_cli twoqphys ${CMAKE_CURRENT_SOURCE_DIR}/corpus_twoq/twoq_cases.json)
add_test(NAME midcirc COMMAND qhal_research_cli midcirc ${CMAKE_CURRENT_SOURCE_DIR}/corpus_mid)
add_test(NAME calibphys COMMAND qhal_research_cli calibphys ${CMAKE_CURRENT_SOURCE_DIR}/corpus_calib/calib_cases.json)
add_test(NAME cx COMMAND qhal_research_cli cx)
add_test(NAME discover COMMAND qhal_research_cli discover)
add_test(NAME calibrate COMMAND qhal_research_cli calibrate)
add_test(NAME mechanism COMMAND qhal_research_cli mechanism)
add_test(NAME rare COMMAND qhal_research_cli rare)
add_test(NAME coverage COMMAND qhal_research_cli coverage)
add_test(NAME blind COMMAND qhal_research_cli blind)

add_executable(example_01_bell examples/01_bell.cpp)
target_link_libraries(example_01_bell PRIVATE qhal_research)

add_executable(example_02_noise examples/02_noise.cpp)
target_link_libraries(example_02_noise PRIVATE qhal_research)

add_executable(example_03_ghz examples/03_ghz.cpp)
target_link_libraries(example_03_ghz PRIVATE qhal_research)

add_executable(example_04_qft examples/04_qft.cpp)
target_link_libraries(example_04_qft PRIVATE qhal_research)

add_executable(example_05_grover examples/05_grover.cpp)
target_link_libraries(example_05_grover PRIVATE qhal_research)

add_executable(example_06_transpile examples/06_transpile.cpp)
target_link_libraries(example_06_transpile PRIVATE qhal_research)

add_executable(example_07_pulse_budget examples/07_pulse_budget.cpp)
target_link_libraries(example_07_pulse_budget PRIVATE qhal_research)

add_executable(example_08_manifest examples/08_manifest.cpp)
target_link_libraries(example_08_manifest PRIVATE qhal_research)

add_executable(example_09_surface examples/09_surface.cpp)
target_link_libraries(example_09_surface PRIVATE qhal_research)

add_executable(example_10_qec examples/10_qec.cpp)
target_link_libraries(example_10_qec PRIVATE qhal_research)

