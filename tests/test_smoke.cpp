#include <rapidht/transform.h>
#include <rapidht/utilities.h>

#include <gtest/gtest.h>

#include <cmath>
#include <numeric>
#include <string>
#include <vector>

#include "test_support.h" // SKIP_IF_NO_CUDA

using namespace RapiDHT;

// Element-wise closeness, reported as a single assertion.
template <typename T>
void ExpectVectorsNear(const std::vector<T>& a, const std::vector<T>& b, double tol = 1e-6)
{
    ASSERT_EQ(a.size(), b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        ASSERT_NEAR(a[i], b[i], tol) << "Mismatch at index " << i;
    }
}

// ---- 1D ----
// ------- CPU ------
TEST(FDHT, Test1D_Small_CPU)
{
    size_t width = 8;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ width });
    auto transformed = original;

    HartleyTransform<double> ht(width, 0, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test1D_Large_CPU)
{
    size_t width = 1 << 16; // 65536
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ width });
    auto transformed = original;

    HartleyTransform<double> ht(width, 0, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

// ------- GPU ------
TEST(FDHT, Test1D_Small_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 8;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ width });
    auto transformed = original;

    HartleyTransform<double> ht(width, 0, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test1D_Large_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 1 << 12; // 4096
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ width });
    auto transformed = original;

    HartleyTransform<double> ht(width, 0, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

// ---- 2D ----
// ------- CPU ------
TEST(FDHT, Test2D_Small_CPU)
{
    size_t width = 4;
    size_t height = 4;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test2D_Large_CPU)
{
    size_t width = 256;
    size_t height = 256;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test2D_Large_Different_Sizes_CPU)
{
    size_t width = 128;
    size_t height = 4096;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

// ------- GPU ------
TEST(FDHT, Test2D_Small_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 4;
    size_t height = 4;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test2D_Large_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 256;
    size_t height = 256;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

/* developing
TEST(FDHT, Test2D_Large_Different_Sizes_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 128;
    size_t height = 4096;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, 0, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}*/

// ---- 3D ----
// ------- CPU ------
TEST(FDHT, Test3D_Small_CPU)
{
    size_t width = 4;
    size_t height = 4;
    size_t depth = 4;
    auto mode = Modes::CPU;

    auto original = MakeData<float>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<float> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test3D_Large_CPU)
{
    size_t width = 256;
    size_t height = 256;
    size_t depth = 256;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test3D_Large_Different_Sizes_CPU)
{
    size_t width = 128;
    size_t height = 256;
    size_t depth = 512;
    auto mode = Modes::CPU;

    auto original = MakeData<double>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

// ------- GPU ------
TEST(FDHT, Test3D_Small_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 4;
    size_t height = 4;
    size_t depth = 4;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

TEST(FDHT, Test3D_Large_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 256;
    size_t height = 256;
    size_t depth = 256;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}

/* developing
TEST(FDHT, Test3D_Large_Different_Sizes_GPU)
{
    SKIP_IF_NO_CUDA();
    size_t width = 128;
    size_t height = 256;
    size_t depth = 512;
    auto mode = Modes::GPU;

    auto original = MakeData<double>({ height, width, depth });
    auto transformed = original;

    HartleyTransform<double> ht(width, height, depth, mode);
    ht.ForwardTransform(transformed.data());
    ht.InverseTransform(transformed.data());

    ExpectVectorsNear(original, transformed);
}*/

// ---------------------------------------------------------------------------
// The command-line helpers of <rapidht/utilities.h> (B-703)
// ---------------------------------------------------------------------------

TEST(Utilities, ParseDimsAndDevice)
{
    EXPECT_EQ(ParseDims("16"), (std::vector<size_t> { 16 }));
    EXPECT_EQ(ParseDims("16x8x4"), (std::vector<size_t> { 16, 8, 4 }));
    EXPECT_EQ(ParseDevice("CPU"), Modes::CPU);
    EXPECT_EQ(ParseDevice("GPU"), Modes::GPU);
    EXPECT_EQ(ParseDevice("RFFT"), Modes::RFFT);
    EXPECT_EQ(ParseDevice("GPUFactored"), Modes::GPUFactored);
    EXPECT_EQ(ParseDevice("GPUFFT"), Modes::GPUFFT);
    EXPECT_THROW(ParseDevice("cpu"), std::runtime_error);
}

TEST(Utilities, ParseArgsLeavesAbsentAxesAtZero)
{
    // An axis not given is 0, as HartleyTransform takes it: "1024 RFFT" is a 1D
    // transform, which RFFT accepts (it used to come out 1024 x 1 x 1 and be refused).
    std::string prog = "prog", dims1 = "1024", rfft = "RFFT", dims2 = "8x4", dims3 = "8x4x2";
    char* one[] = { prog.data(), dims1.data(), rfft.data() };
    auto cfg = ParseArgs(3, one);
    EXPECT_EQ(cfg.width, 1024u);
    EXPECT_EQ(cfg.height, 0u);
    EXPECT_EQ(cfg.depth, 0u);
    EXPECT_EQ(cfg.mode, Modes::RFFT);
    EXPECT_NO_THROW(HartleyTransform<double>(cfg.width, cfg.height, cfg.depth, cfg.mode));
    char* two[] = { prog.data(), dims2.data() };
    cfg = ParseArgs(2, two);
    EXPECT_EQ(cfg.height, 4u);
    EXPECT_EQ(cfg.depth, 0u);
    EXPECT_EQ(cfg.mode, Modes::CPU);
    char* three[] = { prog.data(), dims3.data() };
    EXPECT_EQ(ParseArgs(2, three).depth, 2u);
    char* none[] = { prog.data() };
    EXPECT_THROW(ParseArgs(1, none), std::runtime_error);
}
