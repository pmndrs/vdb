// K7.13 upstream repro 1: nanovdb::io::readGrid(file, n) for n >= 1 inside a multi-grid segment.
// MIT, Copyright (c) 2026 Dennis Smolek and Poimandres contributors.
//
// Writes two fog spheres ("a", radius 8; "b", radius 16) as ONE segment (io::writeGrid of a merged
// handle, as nanovdb_convert does for a .vdb with several grids) and as one segment per grid
// (io::writeGrids), with each codec this build has, then reads each grid by index and by name.
//
//   c++ -std=c++17 -O1 -DNANOVDB_USE_ZIP -DNANOVDB_USE_BLOSC -I<prefix>/include -I<blosc dir> \
//     readgrid_index.cpp nanovdb_blosc.o -lz -o readgrid_index && ./readgrid_index
#include <nanovdb/GridHandle.h>
#include <nanovdb/io/IO.h>
#include <nanovdb/tools/CreatePrimitives.h>

#include <cstdio>
#include <string>
#include <vector>

using namespace nanovdb;

static void read(const std::string& file, const char* how, int n, const char* name)
{
    try {
        auto h = name ? io::readGrid(file, std::string(name)) : io::readGrid(file, n);
        std::printf("  readGrid(file, %s) -> \"%s\" (%llu bytes)\n", how, h.gridMetaData()->shortGridName(),
                    (unsigned long long)h.gridMetaData()->gridSize());
    } catch (const std::exception& e) {
        std::printf("  readGrid(file, %s) -> throws: %s\n", how, e.what());
    }
}

int main()
{
    std::vector<GridHandle<HostBuffer>> handles;
    handles.push_back(tools::createFogVolumeSphere<float>(8.0, Vec3d(0), 1.0, 3.0, Vec3d(0), "a"));
    handles.push_back(tools::createFogVolumeSphere<float>(16.0, Vec3d(0), 1.0, 3.0, Vec3d(0), "b"));
    std::printf("a: %llu bytes, b: %llu bytes\n", (unsigned long long)handles[0].bufferSize(),
                (unsigned long long)handles[1].bufferSize());
    const auto merged = mergeGrids(handles);

    std::vector<std::pair<io::Codec, const char*>> codecs = {{io::Codec::NONE, "NONE"}};
#ifdef NANOVDB_USE_ZIP
    codecs.push_back({io::Codec::ZIP, "ZIP"});
#endif
#ifdef NANOVDB_USE_BLOSC
    codecs.push_back({io::Codec::BLOSC, "BLOSC"});
#endif
    for (auto [codec, label] : codecs) {
        const std::string one = std::string("one_segment_") + label + ".nvdb";
        io::writeGrid(one, merged, codec); // one segment: FileHeader, both FileMetaData, both grids
        std::printf("%s, one segment (io::writeGrid of mergeGrids):\n", label);
        read(one, "0", 0, nullptr);
        read(one, "1", 1, nullptr); // expected "b"
        read(one, "\"b\"", 0, "b");

        const std::string per = std::string("per_grid_") + label + ".nvdb";
        io::writeGrids(per, handles, codec); // one segment per grid
        std::printf("%s, one segment per grid (io::writeGrids):\n", label);
        read(per, "0", 0, nullptr);
        read(per, "1", 1, nullptr);
        read(per, "\"b\"", 0, "b");
    }
    return 0;
}
