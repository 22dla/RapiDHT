# Keep GoogleTest out of `install`: without this its own install rules ship
# gtest headers and libraries alongside RapiDHT's.
set(INSTALL_GTEST OFF CACHE BOOL "" FORCE)

add_subdirectory(
    "${CMAKE_SOURCE_DIR}/3dparty/googletest"        # sources
    "${CMAKE_BINARY_DIR}/3dparty/googletest-build"  # build directory
    EXCLUDE_FROM_ALL
)

include(GoogleTest)

# Every TEST() is registered with CTest individually via gtest_discover_tests,
# so skipped GPU cases stay visible in the report.
set(RAPIDHT_TEST_SUITES
    test_smoke
    test_correctness
    test_convolution
    test_filters
    test_minkowski
    test_factored
    test_factored_kernels
    test_distributed
)

foreach(SUITE ${RAPIDHT_TEST_SUITES})
    add_executable(${SUITE} "${SUITE}.cpp")
    target_link_libraries(${SUITE} PRIVATE coreht gtest_main rapidht_warnings)
    gtest_discover_tests(${SUITE})
    # test_factored* check internal code (R-4): the host reference and the
    # device kernels compiled for the host.
    if(SUITE MATCHES "^test_factored" OR SUITE STREQUAL "test_distributed")
        target_include_directories(${SUITE} PRIVATE "${CMAKE_SOURCE_DIR}/src")
    endif()
    # R-5: test_factored puts integer volumes on the device itself (cudaMalloc)
    # for internal::DeviceAccess, which takes raw device pointers.
    if(SUITE STREQUAL "test_factored" AND RAPIDHT_WITH_CUDA)
        target_link_libraries(${SUITE} PRIVATE CUDA::cudart)
    endif()
    install(TARGETS ${SUITE} DESTINATION bin)
endforeach()

# B-002: the distributed transform under mpiexec, at 1-4 processes. Its own
# main (MPI_Init around GoogleTest), so gtest rather than gtest_main. One
# OpenMP thread a process, so four processes do not fight over the cores; and
# leave Open MPI free to place more processes than cores (a CI runner has two):
# OMPI_MCA_* for Open MPI 4, PRTE_MCA_* for 5. Other MPIs ignore both.
if(RAPIDHT_WITH_MPI)
    add_executable(test_mpi test_mpi.cpp)
    target_link_libraries(test_mpi PRIVATE coreht gtest rapidht_warnings)
    foreach(RAPIDHT_NP 1 2 3 4)
        add_test(NAME Mpi.DistributedTransform_np${RAPIDHT_NP}
            COMMAND ${MPIEXEC_EXECUTABLE} ${MPIEXEC_NUMPROC_FLAG} ${RAPIDHT_NP} ${MPIEXEC_PREFLAGS}
                    $<TARGET_FILE:test_mpi> ${MPIEXEC_POSTFLAGS})
        set_tests_properties(Mpi.DistributedTransform_np${RAPIDHT_NP} PROPERTIES ENVIRONMENT
            "OMP_NUM_THREADS=1;OMPI_MCA_rmaps_base_oversubscribe=1;PRTE_MCA_rmaps_default_mapping_policy=:oversubscribe")
    endforeach()
endif()
