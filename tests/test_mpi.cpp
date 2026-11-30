/*
 * Project: RapiDHT
 * File: tests/test_mpi.cpp
 * Brief: B-002 -- DistributedHartleyTransform under mpirun, against the
 *        single-process transform of the whole volume on every rank.
 *
 * Registered with CTest at 1, 2, 3 and 4 processes (tests/CMakeLists.txt). A
 * failure on any rank makes that rank exit non-zero, and mpirun with it. Only
 * rank 0 prints the GoogleTest report; the others print their failures.
 */

#include <rapidht/distributed.h>
#include <rapidht/transform.h>

#include <gtest/gtest.h>

#include <mpi.h>

#include <cstdio>
#include <string>
#include <vector>

#include "test_support.h"

using namespace RapiDHT;
using namespace rapidht_test;

namespace {

/// This rank's planes of a whole volume.
template <typename T>
std::vector<T> SlabOf(const std::vector<double>& global, const DistributedHartleyTransform<T>& ht, size_t plane)
{
    const auto first = global.begin() + static_cast<std::ptrdiff_t>(ht.LocalDepthStart() * plane);
    return std::vector<T>(first, first + static_cast<std::ptrdiff_t>(ht.LocalSize()));
}

template <typename T>
void ExpectSlabClose(const std::vector<T>& slab, const std::vector<double>& global,
    const DistributedHartleyTransform<T>& ht, size_t plane, double tolerance)
{
    const auto first = global.begin() + static_cast<std::ptrdiff_t>(ht.LocalDepthStart() * plane);
    const std::vector<double> expected(first, first + static_cast<std::ptrdiff_t>(ht.LocalSize()));
    // Scaled by the largest value of the whole volume, which every rank knows,
    // rather than of its own slab (which may be empty).
    const double tol = tolerance * std::max(MaxAbs(global), 1.0);
    ASSERT_EQ(slab.size(), expected.size());
    for (size_t i = 0; i < slab.size(); ++i) {
        ASSERT_NEAR(static_cast<double>(slab[i]), expected[i], tol) << "rank " << ht.Rank() << ", index " << i;
    }
}

template <typename T>
void ExpectMatchesSingleProcess(size_t w, size_t h, size_t d, MPI_Comm comm, double tolerance)
{
    SCOPED_TRACE(std::to_string(w) + " x " + std::to_string(h) + " x " + std::to_string(d));
    const size_t plane = w * h;
    const auto signal = MakeSignal(plane * d);
    std::vector<double> truth = signal, separableTruth = signal;
    HartleyTransform<double>(w, h, d, Modes::CPU).ForwardTransform(truth.data());
    HartleyTransform<double>(w, h, d, Modes::CPU).ForwardSeparable(separableTruth.data());

    DistributedHartleyTransform<T> ht(w, h, d, comm);
    auto slab = SlabOf<T>(signal, ht, plane);
    ht.ForwardTransform(slab.data());
    ExpectSlabClose(slab, truth, ht, plane, tolerance);
    ht.InverseTransform(slab.data());
    ExpectSlabClose(slab, signal, ht, plane, tolerance);
    slab = SlabOf<T>(signal, ht, plane);
    ht.ForwardSeparable(slab.data());
    ExpectSlabClose(slab, separableTruth, ht, plane, tolerance);
}

} // namespace

TEST(Mpi, SlabsCoverTheVolume)
{
    DistributedHartleyTransform<float> ht(8, 4, 16);
    int size = 0;
    MPI_Comm_size(MPI_COMM_WORLD, &size);
    EXPECT_EQ(ht.Size(), size);
    unsigned long long local = ht.LocalSize(), total = 0;
    MPI_Allreduce(&local, &total, 1, MPI_UNSIGNED_LONG_LONG, MPI_SUM, MPI_COMM_WORLD);
    EXPECT_EQ(total, 8ull * 4 * 16);
    EXPECT_EQ(ht.LocalSize(), ht.LocalDepth() * 8 * 4);
}

TEST(Mpi, MatchesSingleProcess)
{
    // 2 planes on 3 or 4 processes: some hold none.
    ExpectMatchesSingleProcess<double>(16, 8, 4, MPI_COMM_WORLD, 1e-12);
    ExpectMatchesSingleProcess<double>(8, 16, 32, MPI_COMM_WORLD, 1e-12);
    ExpectMatchesSingleProcess<double>(32, 4, 2, MPI_COMM_WORLD, 1e-12);
    ExpectMatchesSingleProcess<float>(16, 8, 4, MPI_COMM_WORLD, 2e-6);
    ExpectMatchesSingleProcess<float>(64, 32, 16, MPI_COMM_WORLD, 2e-6);
}

TEST(Mpi, WorksOnASubCommunicator)
{
    // Even and odd ranks each transform a volume of their own.
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm half = MPI_COMM_NULL;
    MPI_Comm_split(MPI_COMM_WORLD, rank % 2, rank, &half);
    if (rank % 2 == 0) {
        ExpectMatchesSingleProcess<double>(8, 8, 8, half, 1e-12);
    } else {
        ExpectMatchesSingleProcess<double>(4, 16, 8, half, 1e-12);
    }
    MPI_Comm_free(&half);
}

TEST(Mpi, RejectsExtentsThatAreNotPowersOfTwoOnEveryRank)
{
    EXPECT_THROW(DistributedHartleyTransform<float>(12, 8, 8), std::invalid_argument);
    EXPECT_THROW(DistributedHartleyTransform<float>(8, 8, 0), std::invalid_argument);
}

namespace {

/// What the other ranks print instead of the full report: their failures, with the rank.
class FailuresOnly : public ::testing::EmptyTestEventListener {
public:
    explicit FailuresOnly(int rank): _rank(rank) { }

    void OnTestPartResult(const ::testing::TestPartResult& result) override
    {
        if (result.failed()) {
            std::fprintf(stderr, "[rank %d] %s:%d: %s\n", _rank, result.file_name() ? result.file_name() : "?",
                result.line_number(), result.summary());
        }
    }

private:
    int _rank;
};

} // namespace

int main(int argc, char** argv)
{
    MPI_Init(&argc, &argv);
    ::testing::InitGoogleTest(&argc, argv);
    int rank = 0;
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    if (rank != 0) {
        auto& listeners = ::testing::UnitTest::GetInstance()->listeners();
        delete listeners.Release(listeners.default_result_printer());
        listeners.Append(new FailuresOnly(rank));
    }
    const int result = RUN_ALL_TESTS();
    MPI_Finalize();
    return result;
}
