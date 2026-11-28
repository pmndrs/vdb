// K7.13 upstream repro 2: tools::isValid / nanovdb_validate rejects every FpN grid with more than one leaf.
// MIT, Copyright (c) 2026 Dennis Smolek and Poimandres contributors.
//
// Builds the same fog sphere as Float, Fp8 and FpN with NanoVDB's own createFogVolumeSphere (breadth-first,
// as every NanoVDB builder writes) and validates each with tools::isValid(grid, CheckMode::Full). checkGrid
// steps its expected leaf pointer with `n0++`, i.e. by sizeof(LeafNode<FpN>) = 96 bytes, but an FpN leaf is
// 96 + 64 * bitWidth bytes (LeafData<FpN>::memUsage(), FIXED_SIZE = false), so the second leaf "is not
// stored breadth-first".
//
//   c++ -std=c++17 -O1 -I<prefix>/include validate_fpn.cpp -o validate_fpn && ./validate_fpn
#include <nanovdb/tools/CreatePrimitives.h>
#include <nanovdb/tools/GridValidator.h>

#include <cstdio>

using namespace nanovdb;

template<typename BuildT>
static void check(const char* label, const GridHandle<HostBuffer>& handle)
{
    const auto* grid = handle.grid<BuildT>();
    char error[256];
    tools::checkGrid(grid, error, CheckMode::Full);
    std::printf("%-6s leaves %5u: checkGrid(Full) -> %s\n", label, grid->tree().nodeCount(0), error[0] ? error : "ok");
}

int main()
{
    // A small sphere inside one leaf (centre 3.5, radius 2.5, half-width 0.5), then one with many leaves.
    const struct { double radius, centre, halfWidth; } spheres[] = {{2.5, 3.5, 0.5}, {20.0, 0.0, 3.0}};
    for (const auto& s : spheres) {
        const Vec3d c(s.centre);
        check<float>("Float", tools::createFogVolumeSphere<float>(s.radius, c, 1.0, s.halfWidth, Vec3d(0), "float"));
        check<Fp8>("Fp8", tools::createFogVolumeSphere<Fp8>(s.radius, c, 1.0, s.halfWidth, Vec3d(0), "fp8"));
        check<FpN>("FpN", tools::createFogVolumeSphere<FpN>(s.radius, c, 1.0, s.halfWidth, Vec3d(0), "fpn"));
    }
    return 0;
}
