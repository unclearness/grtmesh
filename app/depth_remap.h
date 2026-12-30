// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#ifndef GRTMESH_APP_DEPTH_REMAP_H_
#define GRTMESH_APP_DEPTH_REMAP_H_

#include <cstddef>
#include <cstdint>

namespace grtmesh::app {

// Nearest-neighbor depth remap through fixed-point undistortion maps
// (grtmesh::BuildUndistortMaps layout), 0 outside the image. Same rule as
// RemapDepthKernel: integer coordinates are pixel centers and a sub-pixel
// index of at least one half (16 / 32) selects the next pixel. It replaces
// cv::remap INTER_NEAREST, whose rounding depends on the OpenCV version (4.x
// selects the next pixel below one half instead).
inline void RemapDepthNearest(const float* src, float* dst, int width,
                              int height, const int16_t* map_xy,
                              const uint16_t* map_frac) {
  const size_t count = static_cast<size_t>(width) * height;
  for (size_t i = 0; i < count; ++i) {
    const int a = map_frac[i] & 1023;
    const int sx = map_xy[2 * i] + ((a & 31) >= 16 ? 1 : 0);
    const int sy = map_xy[2 * i + 1] + ((a >> 5) >= 16 ? 1 : 0);
    dst[i] = sx >= 0 && sx < width && sy >= 0 && sy < height
                 ? src[static_cast<size_t>(sy) * width + sx]
                 : 0.f;
  }
}

}  // namespace grtmesh::app

#endif  // GRTMESH_APP_DEPTH_REMAP_H_
