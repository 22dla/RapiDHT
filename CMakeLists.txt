cmake_minimum_required(VERSION 3.18 FATAL_ERROR)

# A CUDA build needs a C++ compiler nvcc accepts, and project() below is where
# the compiler gets fixed for good. If the default one is too new for the
# installed toolkit, this picks an installed g++-N that is not -- unless the
# user, a preset or a toolchain file has already chosen. See the file itself.
include(${CMAKE_CURRENT_LIST_DIR}/cmake/CudaHostCompiler.cmake)

# Project. CUDA is enabled later, on demand -- see RAPIDHT_WITH_CUDA.
project(RapiDHT LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

# Export compile commands for clangd/clang tooling
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# ---------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------
option(RAPIDHT_WITH_CUDA "Build the CUDA/cuBLAS GPU backend (Modes::GPU)" OFF)
option(RAPIDHT_WITH_MPI  "Build the MPI-distributed 3D transform (DistributedHartleyTransform, <rapidht/distributed.h>)" OFF)
option(RAPIDHT_BUILD_TESTS "Build the test executables" ON)
# Off by default: enabling it makes the configure step fetch Google Benchmark,
# so the default build stays buildable without network access.
option(RAPIDHT_BUILD_BENCHMARKS "Build the benchmark executable" OFF)
option(ENABLE_PROFILING "Enable function profiling" OFF)
option(RAPIDHT_WARNINGS_AS_ERRORS "Turn compiler warnings into errors" OFF)
# Set by pyproject.toml (scikit-build-core); needs nanobind, so off for plain C++ builds.
option(RAPIDHT_BUILD_PYTHON "Build the Python module (python/)" OFF)

# Set folder to installing
set(CMAKE_INSTALL_PREFIX ${CMAKE_CURRENT_SOURCE_DIR}/install)

# ---------------------------------------------------------------------------
# Optional dependencies
# ---------------------------------------------------------------------------
if(RAPIDHT_WITH_CUDA)
    # Must come before enable_language(CUDA), for two reasons. CMake fills
    # CMAKE_CUDA_ARCHITECTURES in with a default there, so afterwards there is
    # no way left to tell "the user asked for this" from "CMake guessed it";
    # and targets read the variable when they are created, which is later
    # still.
    #
    # That default is whatever nvcc considers oldest-supported -- 52 on CUDA
    # 12.4. It builds Maxwell SASS and leaves every newer card to JIT our
    # kernels from PTX at first launch, which is neither what anyone wants nor
    # visible in the build log.
    #
    # "all-major" is one real architecture per generation the toolkit supports,
    # so the result runs natively anywhere without a GPU having to be present
    # at configure time -- "native" needs one, and so breaks CI runners that
    # carry the toolkit but no card. It costs one nvcc pass per generation, on
    # a single .cu file.
    #
    # Override for a local build with -DCMAKE_CUDA_ARCHITECTURES=native, or an
    # explicit list such as "86". The cuda, bench and dev presets do: all-major
    # has no sm_86 code, so an RTX 30xx runs the sm_80 build, which leaves the
    # doubled FP32 rate of 8.6 unused -- 19 % slower at 128^3 in the factored
    # path (R-4 step 2.0a, docs/R4_PLAN.md).
    if(NOT DEFINED CMAKE_CUDA_ARCHITECTURES AND CMAKE_VERSION VERSION_GREATER_EQUAL 3.23)
        set(CMAKE_CUDA_ARCHITECTURES all-major)
    endif()

    # Compile the device code with the same host compiler as everything else.
    #
    # Left alone, nvcc picks its own: Ubuntu's nvidia-cuda-toolkit package ships
    # a g++ of the newest version that toolkit accepts and puts it first on
    # PATH. On a machine whose default compiler is newer -- CUDA 12.4 caps at
    # GCC 13, Ubuntu 25.10 ships GCC 15 -- that quietly builds kernels.cu with
    # one GCC and every .cpp with another, and links the two ABIs together.
    #
    # The result is not a configure error but an undefined reference at 90% of
    # the build, in the cold sections that only appear at -O2, so a Debug build
    # says nothing is wrong. `__cxa_call_terminate' was the symbol here.
    #
    # Pointing nvcc at CMAKE_CXX_COMPILER makes it refuse an unsupported
    # version up front, with a message that names the problem.
    if(NOT DEFINED CMAKE_CUDA_HOST_COMPILER)
        set(CMAKE_CUDA_HOST_COMPILER "${CMAKE_CXX_COMPILER}")
    endif()

    # Ask nvcc whether it will accept that host compiler, before
    # enable_language(CUDA) does it for us. When the compiler was left to
    # cmake/CudaHostCompiler.cmake, getting here with a refusal means no
    # installed GCC suits this toolkit. It refuses with a clear enough
    # message of its own, but wrapped in a CMake compiler-identification
    # failure and a stack trace through three CMake modules, which buries what
    # to do about it. Probing first turns that into one paragraph.
    #
    # Only nvcc itself is looked for here, with find_program rather than
    # find_package(CUDAToolkit). CUDAToolkit does work before the language is
    # enabled, but it then has to deduce the toolkit root from nvcc's own
    # location, and on Debian and Ubuntu that gives /usr/lib/nvidia-cuda-toolkit
    # while the headers are in /usr/include -- so it fails to find
    # cuda_runtime.h and stops the configure. After enable_language(CUDA) it
    # gets the root from the compiler instead and is fine, which is where the
    # call still is.
    # The two names are not interchangeable. find_program writes to the cache,
    # and a normal variable of the same name would shadow what it found: setting
    # RAPIDHT_NVCC to an empty CMAKE_CUDA_COMPILER first and then searching into
    # it left the empty normal variable in place, so the probe below was silently
    # skipped and this whole block did nothing.
    if(CMAKE_CUDA_COMPILER)
        set(RAPIDHT_NVCC "${CMAKE_CUDA_COMPILER}")
    else()
        find_program(RAPIDHT_NVCC_PROGRAM NAMES nvcc
                     HINTS ENV CUDA_PATH ENV CUDA_HOME ENV CUDA_TOOLKIT_ROOT_DIR
                     PATH_SUFFIXES bin)
        set(RAPIDHT_NVCC "${RAPIDHT_NVCC_PROGRAM}")
    endif()

    # No nvcc to ask means no probe. enable_language(CUDA) below will report a
    # missing compiler perfectly well on its own.
    if(RAPIDHT_NVCC AND EXISTS "${RAPIDHT_NVCC}")
        set(RAPIDHT_CUDA_PROBE ${CMAKE_CURRENT_BINARY_DIR}/rapidht_host_compiler_probe.cu)
        file(WRITE ${RAPIDHT_CUDA_PROBE} "#include <cuda_runtime.h>\nint main() { return 0; }\n")
        execute_process(
            COMMAND ${RAPIDHT_NVCC}
                    -ccbin ${CMAKE_CUDA_HOST_COMPILER} -E ${RAPIDHT_CUDA_PROBE}
            RESULT_VARIABLE RAPIDHT_CUDA_PROBE_RESULT
            OUTPUT_QUIET
            ERROR_VARIABLE RAPIDHT_CUDA_PROBE_ERROR
        )
        if(NOT RAPIDHT_CUDA_PROBE_RESULT EQUAL 0)
            set(RAPIDHT_TRIED_NOTE "")
            if(RAPIDHT_HOST_COMPILERS_TRIED)
                set(RAPIDHT_TRIED_NOTE
                    "Compilers tried: ${RAPIDHT_HOST_COMPILERS_TRIED}\n")
            endif()
            message(FATAL_ERROR
                "This CUDA toolkit will not accept the C++ compiler this build "
                "uses.\n"
                "  C++ compiler: ${CMAKE_CXX_COMPILER} "
                "(${CMAKE_CXX_COMPILER_ID} ${CMAKE_CXX_COMPILER_VERSION})\n"
                "  nvcc:         ${RAPIDHT_NVCC}\n"
                "Every toolkit caps the host compiler version it supports. Letting "
                "nvcc fall back to one it likes is not a fix: the distribution's "
                "CUDA package ships its own compiler and puts it first on PATH, so "
                "the device code would be built with one and every .cpp with "
                "another, and the two ABIs linked together. That fails later, at "
                "link time, in optimised builds only.\n"
                "${RAPIDHT_TRIED_NOTE}"
                "If the compiler was not named explicitly, none of the installed "
                "GCC versions suits this toolkit. Install one it accepts -- for "
                "CUDA 12.4 that is GCC 13 or older:\n"
                "  sudo apt install g++-13\n"
                "and configure again from an empty build directory; it is then "
                "picked up by itself. Or install a newer toolkit from NVIDIA "
                "rather than the distribution package. Build without "
                "-DRAPIDHT_WITH_CUDA=ON to skip the GPU backend entirely.\n"
                "If the compiler was named explicitly (-DCMAKE_CXX_COMPILER, the "
                "CXX environment variable, a preset or CMakeUserPresets.json), "
                "that choice is the one being refused. This configure ran in\n"
                "  ${CMAKE_BINARY_DIR}\n"
                "and each preset builds in a directory named after itself, so "
                "that name says which preset the IDE actually chose.\n"
                "nvcc reported:\n${RAPIDHT_CUDA_PROBE_ERROR}")
        endif()
    endif()

    enable_language(CUDA)
    find_package(CUDAToolkit REQUIRED)
    # FindCUDAToolkit takes headers from nvcc's toolkit but looks the libraries
    # up on the usual search path, so a distribution CUDA package left next to
    # a newer NVIDIA toolkit (Ubuntu's nvidia-cuda-dev puts libcudart.so and
    # libcufft.so into /usr/lib/<arch>) gets linked instead of the toolkit's
    # own: the build passes, the tests pass, and every cuFFT timing is of the
    # old library. Refuse such a mix. The runtime library's file name carries
    # its full version on Linux (libcudart.so.13.2.51); elsewhere it does not,
    # and the check is skipped.
    if(TARGET CUDA::cudart AND CUDA_cudart_LIBRARY)
        file(REAL_PATH "${CUDA_cudart_LIBRARY}" _rapidht_cudart_real)
        get_filename_component(_rapidht_cudart_name "${_rapidht_cudart_real}" NAME)
        # Two steps: ${CMAKE_MATCH_n} inside the same if() would be expanded
        # before MATCHES sets it.
        set(_rapidht_cudart_version "")
        if(_rapidht_cudart_name MATCHES "\\.so\\.([0-9]+)\\.([0-9]+)")
            set(_rapidht_cudart_version "${CMAKE_MATCH_1}.${CMAKE_MATCH_2}")
        endif()
        if(_rapidht_cudart_version AND NOT _rapidht_cudart_version STREQUAL
               "${CUDAToolkit_VERSION_MAJOR}.${CUDAToolkit_VERSION_MINOR}")
            message(FATAL_ERROR
                "nvcc is CUDA ${CUDAToolkit_VERSION} (${CUDAToolkit_NVCC_EXECUTABLE}), "
                "but the CUDA libraries found are version "
                "${_rapidht_cudart_version}:\n  ${_rapidht_cudart_real}\n"
                "Another CUDA installation is on the library search path. "
                "Remove it (on Ubuntu: sudo apt purge nvidia-cuda-dev) or point "
                "CUDAToolkit_ROOT at the toolkit to use, then configure with --fresh.")
        endif()
    endif()
    message(STATUS "RapiDHT: CUDA backend ON (toolkit ${CUDAToolkit_VERSION})")
    message(STATUS "RapiDHT: CUDA architectures = ${CMAKE_CUDA_ARCHITECTURES}")
    message(STATUS "RapiDHT: CUDA host compiler = ${CMAKE_CUDA_HOST_COMPILER}")
else()
    message(STATUS "RapiDHT: CUDA backend OFF (Modes::GPU will throw at runtime)")
endif()

if(RAPIDHT_WITH_MPI)
    find_package(MPI REQUIRED COMPONENTS CXX)
    message(STATUS "RapiDHT: MPI backend ON (${MPI_CXX_VERSION})")
else()
    message(STATUS "RapiDHT: MPI backend OFF (no DistributedHartleyTransform)")
endif()

# ---------------------------------------------------------------------------
# Generated feature-flag header
# ---------------------------------------------------------------------------
# Generated under a rapidht/ directory so that it is reached the same way as
# every other public header, as <rapidht/config.h>.
set(RAPIDHT_GENERATED_INCLUDE_DIR ${CMAKE_CURRENT_BINARY_DIR}/generated)
configure_file(
    ${CMAKE_CURRENT_SOURCE_DIR}/cmake/rapidht_config.h.in
    ${RAPIDHT_GENERATED_INCLUDE_DIR}/rapidht/config.h
    @ONLY
)

# Public headers are included as <rapidht/...>, so the search path is the
# directory above them. The internal headers are not here: src/ is added to the
# library target's own include path instead, so nothing outside it can reach
# them.
include_directories(include)
include_directories(${RAPIDHT_GENERATED_INCLUDE_DIR})

if(ENABLE_PROFILING)
    # Its own name: a global DEBUG reached every target and consumer (B-703).
    add_compile_definitions(RAPIDHT_PROFILE)
endif()

# ---------------------------------------------------------------------------
# Warnings
# ---------------------------------------------------------------------------
# An interface target rather than add_compile_options, which would also apply
# to 3dparty/googletest: warnings in vendored code are not ours to fix, and
# burying our own in that noise is how they came to be ignored in the first
# place. Every RapiDHT target links this; nothing else does.
#
# Guarded by COMPILE_LANGUAGE:CXX because these flags reach nvcc otherwise,
# which does not accept them directly -- host flags have to go through
# -Xcompiler.
add_library(rapidht_warnings INTERFACE)
if(MSVC)
    target_compile_options(rapidht_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
    if(RAPIDHT_WARNINGS_AS_ERRORS)
        target_compile_options(rapidht_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:/WX>)
    endif()
else()
    target_compile_options(rapidht_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Wall;-Wextra>)
    if(RAPIDHT_WARNINGS_AS_ERRORS)
        target_compile_options(rapidht_warnings INTERFACE $<$<COMPILE_LANGUAGE:CXX>:-Werror>)
    endif()
endif()

# clangd reads compile_commands.json from the source root (see .clangd), but
# CMake writes it into the build directory, whose name changes with the preset.
# Link the root copy to this build's database, so the editor always sees the
# preset configured last -- without each machine having to set up its IDE.
#
# A symlink rather than a copy: the database is written after this runs and
# rewritten on every reconfigure. Skipped on Windows, where symlinks need extra
# privileges and the Visual Studio generators write no database anyway, and
# when RapiDHT is a subproject of someone else's build.
#
# Not for a pip build either: its build directory is scikit-build-core's, and
# relinking would point the editor at it. Nor for a build directory outside the
# source tree -- a throwaway check, which should leave the editor on the preset
# build it was using.
string(FIND "${CMAKE_BINARY_DIR}/" "${CMAKE_SOURCE_DIR}/" rapidht_binary_in_source)
if(CMAKE_EXPORT_COMPILE_COMMANDS AND NOT WIN32 AND NOT SKBUILD
   AND CMAKE_SOURCE_DIR STREQUAL PROJECT_SOURCE_DIR
   AND NOT CMAKE_SOURCE_DIR STREQUAL CMAKE_BINARY_DIR
   AND rapidht_binary_in_source EQUAL 0)
    file(CREATE_LINK "${CMAKE_BINARY_DIR}/compile_commands.json"
        "${CMAKE_SOURCE_DIR}/compile_commands.json"
        RESULT rapidht_link_result SYMBOLIC)
    if(NOT rapidht_link_result EQUAL 0)
        message(STATUS "compile_commands.json not linked into the source tree: ${rapidht_link_result}")
    endif()
endif()

# The Python module is a shared library and coreht is linked into it.
if(RAPIDHT_BUILD_PYTHON)
    set(CMAKE_POSITION_INDEPENDENT_CODE ON)
endif()

add_subdirectory(src)

if(RAPIDHT_BUILD_PYTHON)
    add_subdirectory(python)
endif()

enable_testing()

if(RAPIDHT_BUILD_TESTS)
    add_subdirectory(tests)
    add_subdirectory(examples)
endif()

if(RAPIDHT_BUILD_BENCHMARKS)
    add_subdirectory(benchmarks)
endif()

# Install targets
install(TARGETS coreht DESTINATION lib)
install(DIRECTORY ${CMAKE_CURRENT_SOURCE_DIR}/include/ DESTINATION include)
install(FILES ${RAPIDHT_GENERATED_INCLUDE_DIR}/rapidht/config.h DESTINATION include/rapidht)
