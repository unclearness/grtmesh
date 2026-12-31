// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#ifndef GRTMESH_SRC_GRTMESH_REGISTRATION_GRID_H_
#define GRTMESH_SRC_GRTMESH_REGISTRATION_GRID_H_

#include <vector>

#include "grtmesh/input_preprocessor.h"

namespace grtmesh::detail {

// Map color pixel centers to the actual integer z-buffer dimensions. Using
// the nominal scale here would leave a partial cell at the far image edge.
struct RegistrationAxis {
  int cells = 0;
  std::vector<int> offsets;

  explicit RegistrationAxis(int pixels)
      : cells(static_cast<int>(pixels * kDepthInColorScale)), offsets(pixels) {
    for (int i = 0; i < pixels; ++i) {
      offsets[i] = static_cast<int>((i + 0.5) * cells / pixels);
    }
  }
};

}  // namespace grtmesh::detail

#endif  // GRTMESH_SRC_GRTMESH_REGISTRATION_GRID_H_
