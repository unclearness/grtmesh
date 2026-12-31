// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include <algorithm>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "app/util.h"

namespace {

using grtmesh::app::SourceFrame;
using grtmesh::app::SourceFramePtr;

void Require(bool ok, const char* message) {
  if (!ok) throw std::runtime_error(message);
}

SourceFramePtr MakeFrame() {
  auto frame = std::make_shared<SourceFrame>();
  frame->color_calibration.width = frame->color_calibration.height = 20;
  frame->color_calibration.intrinsics = {8.f, 8.f, 10.f, 10.f};
  frame->depth_calibration = frame->color_calibration;
  frame->color = cv::Mat3b(20, 20, cv::Vec3b(1, 2, 3));
  frame->depth = cv::Mat1f(20, 20, 0.f);
  return frame;
}

void CheckBoth(const SourceFramePtr& source, const std::vector<float>& expected,
               int repeats) {
  grtmesh::app::UndistortPreprocessor cpu;
  grtmesh::InputPreprocessor gpu;
  cpu.options.depth_far_threshold = gpu.options.depth_far_threshold = 5.f;
  SourceFrame packed = *source;
  packed.depth = source->depth.clone();
  const auto sensor = grtmesh::app::ToSensorFrame(packed);
  Require(cpu.Init({source}) && gpu.Init({sensor}), "preprocessor init");

  std::vector<grtmesh::RgbdFramePtr> host, device;
  for (int i = 0; i < repeats; ++i) {
    Require(cpu.Run({source}, host), "CPU preprocessing");
    Require(gpu.Run({sensor}, device), "GPU preprocessing");
    const auto matches = [&](const grtmesh::DepthImage& image) {
      return !image.empty() && image.size() == expected.size() &&
             std::equal(expected.begin(), expected.end(), image.data());
    };
    Require(matches(host[0]->depth_in_color), "CPU registered depth");
    Require(matches(device[0]->depth_in_color), "GPU registered depth");
  }
}

void StridedDepthRemap() {
  auto source = MakeFrame();
  source->depth_calibration.distortion[0] = 0.49f;
  source->color_calibration = source->depth_calibration;
  cv::Mat1f padded(20, 22, 9.f);
  source->depth = padded(cv::Rect(1, 0, 20, 20));
  Require(!source->depth.isContinuous(), "expected a strided input");
  source->depth.setTo(0.f);

  // At (14,10), x = 0.5 and r^2 = 0.25, so the source is (14.49,10).
  // Quantizing first to 1/32 would pick 15. Output x = 15 maps to 15.957...
  // and reads depth 7, which the far cut should discard.
  source->depth(10, 14) = 1.f;
  source->depth(10, 15) = 2.f;
  source->depth(10, 16) = 7.f;
  std::vector<float> expected(20 * 20, 0.f);
  expected[10 * 20 + 14] = 1.f;
  CheckBoth(source, expected, 1);

  grtmesh::app::UndistortPreprocessor cpu;
  Require(cpu.Init({source}), "CPU init");
  source->depth = padded(cv::Rect(1, 0, 19, 20));
  std::vector<grtmesh::RgbdFramePtr> frames;
  Require(!cpu.Run({source}, frames), "reject depth size mismatch");
  source = MakeFrame();
  Require(!cpu.Run({source, source}, frames), "reject camera count mismatch");
}

void ReuseFrameBuffers() {
  auto source = MakeFrame();
  cv::Mat3b color(20, 22, cv::Vec3b(99, 99, 99));
  source->color = color(cv::Rect(1, 0, 20, 20));
  grtmesh::app::UndistortPreprocessor cpu;
  cpu.options.depth_far_threshold = 5.f;
  Require(cpu.Init({source}), "CPU init");
  std::vector<grtmesh::RgbdFramePtr> frames;
  for (int value : {5, 6}) {
    source->color.setTo(cv::Scalar::all(value));
    source->depth.setTo(value);
    Require(cpu.Run({source}, frames), "CPU pass-through");
    const auto& frame = *frames[0];
    for (size_t i = 0; i < frame.color.size(); ++i) {
      Require(frame.color.data()[i] == value, "strided color copy");
    }
    for (size_t i = 0; i < frame.depth.size(); ++i) {
      const float z = value > 5 ? 0.f : 5.f;
      Require(frame.depth.data()[i] == z && frame.depth_in_color.data()[i] == z,
              "replace all output pixels on reuse");
    }
  }
}

void ProjectAndResolveOcclusion() {
  auto source = MakeFrame();
  source->depth_to_color.translation().z() = -1.f;
  source->depth(10, 10) = 0.5f;  // behind the color camera
  source->depth(9, 9) = 1.f;     // Zc = 0

  // Both points project to (14,14): 10 + 2*2/1 = 10 + 3*4/3.
  // Mirror in y for another collision at (14,6) in reverse scan order.
  source->depth(12, 12) = 2.f;
  source->depth(13, 13) = 4.f;
  source->depth(7, 13) = 4.f;
  source->depth(8, 12) = 2.f;
  // The nearer point has Zc = 1. Cells (5,5) and (5,2) of the 7x7
  // z-buffer expand to two 3x3 blocks after nearest upsampling.
  std::vector<float> expected(20 * 20, 0.f);
  for (int y = 14; y <= 16; ++y) {
    for (int x = 14; x <= 16; ++x) {
      expected[y * 20 + x] = expected[(y - 8) * 20 + x] = 1.f;
    }
  }
  CheckBoth(source, expected, 8);
}

void RejectInvalidInputs() {
  grtmesh::app::UndistortPreprocessor cpu;
  Require(!cpu.Init({}) && !cpu.Init({nullptr}), "reject missing cameras");
  auto tiny = MakeFrame();
  tiny->color_calibration.width = 2;
  tiny->color = cv::Mat3b(20, 2, cv::Vec3b(1, 2, 3));
  std::vector<grtmesh::RgbdFramePtr> frames;
  Require(cpu.Init({tiny}) && !cpu.Run({tiny}, frames),
          "reject empty CPU projection grid");
  grtmesh::InputPreprocessor gpu;
  Require(!gpu.Init({grtmesh::app::ToSensorFrame(*tiny)}),
          "reject empty GPU projection grid");

  // A registered camera never needs the projection grid.
  tiny->depth_calibration = tiny->color_calibration;
  tiny->depth = cv::Mat1f(20, 2, 2.f);
  CheckBoth(tiny, std::vector<float>(40, 2.f), 1);

  auto first = MakeFrame();
  auto second = MakeFrame();
  second->depth_calibration.distortion[0] = 0.1f;
  second->color_calibration = second->depth_calibration;
  auto input = grtmesh::app::ToSensorFrames({first, second});
  Require(gpu.Init(input), "two-camera init");
  std::swap(input[0], input[1]);
  Require(!gpu.Run(input, frames), "reject reordered calibration slots");
  std::swap(input[0], input[1]);
  input[1].depth_to_color.translation().x() = 0.05f;
  Require(!gpu.Run(input, frames), "reject changed depth-to-color transform");
}

void PreprocessingErrorMessage() {
  std::string error;
  Require(
      !grtmesh::app::TryPreprocess(
          []() -> bool { throw std::runtime_error("missing input"); }, error) &&
          error.find("missing input") != std::string::npos,
      "report preprocessing exception");
  Require(!grtmesh::app::TryPreprocess([] { return false; }, error) &&
              error.empty(),
          "do not report stale errors");
}

void ManyToOneProjection() {
  auto source = MakeFrame();
  source->color_calibration.intrinsics = {1.f, 1.f, 12.f, 12.f};
  auto& depth = source->depth_calibration;
  depth.width = 512;
  depth.height = 424;
  depth.intrinsics = {1024.f, 1024.f, 256.f, 212.f};
  source->depth = cv::Mat1f(424, 512);
  // Depth falls along the scan within each of four 106-row bands, so threads
  // working on different bands keep replacing the minimum. Depths are distinct
  // multiples of 2^-17, and the last sample of the top band is nearest.
  const auto falling_depth = [](int y, int x) {
    const int rank = 4 * (y % 106 * 512 + x) + 3 - y / 106;
    return 4.f - static_cast<float>(rank) / (1 << 17);
  };
  for (int y = 0; y < 424; ++y) {
    for (int x = 0; x < 512; ++x) source->depth(y, x) = falling_depth(y, x);
  }
  source->depth(0, 0) = std::numeric_limits<float>::quiet_NaN();
  const float nearest = falling_depth(105, 511);

  // All valid samples project within 0.25 px of (12,12), hence to
  // cell (4,4).
  std::vector<float> expected(20 * 20, 0.f);
  for (int y = 11; y <= 13; ++y) {
    for (int x = 11; x <= 13; ++x) expected[y * 20 + x] = nearest;
  }
  // A lost update is a matter of timing, so repeat.
  CheckBoth(source, expected, 64);
}

// For these samples, exactly three pixel centers per axis share the projected
// cell floor((u + 0.5) * grid_size / image_size). Check the entire footprint.
void RegistrationGridBoundaries() {
  const auto check = [](const SourceFramePtr& source, int w, int h, int x0,
                        int y0) {
    source->color_calibration.width = w;
    source->color_calibration.height = h;
    source->color = cv::Mat3b(h, w, cv::Vec3b(1, 2, 3));
    std::vector<float> expected(w * h, 0.f);
    for (int y = y0; y < y0 + 3; ++y) {
      for (int x = x0; x < x0 + 3; ++x) expected[y * w + x] = 3.f;
    }
    CheckBoth(source, expected, 1);
  };

  // The 298x168 and 179x148 grids must include the last pixel. The two
  // nearer samples at u = w - 0.5 and v = h - 0.5 are just outside.
  for (auto [w, h] : {std::pair{854, 480}, std::pair{512, 424}}) {
    auto source = MakeFrame();
    source->color_calibration.intrinsics = {4.f, 4.f, w - 1.f, h - 1.f};
    source->depth(10, 10) = 3.f;
    source->depth(10, 11) = 1.f;
    source->depth(11, 10) = 2.f;
    check(source, w, h, w - 3, h - 3);
  }

  // Xc/Zc = -1, so u = 960 - 720.5 = 239.5 lies exactly on the boundary
  // of cells 83 and 84 in the 672x378 grid. Scaling the two terms separately
  // can round down to the preceding cell.
  auto source = MakeFrame();
  source->color_calibration.intrinsics = {720.5f, 720.5f, 960.f, 540.f};
  source->depth(10, 2) = 3.f;
  check(source, 1920, 1080, 240, 540);
  source->color_calibration.intrinsics.fx = 720.75f;
  check(source, 1920, 1080, 237, 540);
}

// A registered sample covers the color pixels around its projection: the
// upsampling must not shift the z-buffer. Cells and pixels repeat every 20 px
// (7 cells), so shifts of the principal point over 20 px reach all sub-pixel
// positions.
void RegisteredSamplesAreCentered() {
  constexpr int kW = 200, kH = 160, kSpacing = 12, kShifts = 47;
  constexpr double kCell = 1. / grtmesh::kDepthInColorScale;
  double sum_x[2] = {}, sum_y[2] = {}, farthest = 0;
  int samples = 0;
  for (int shift = 0; shift < kShifts; ++shift) {
    auto source = MakeFrame();
    auto& color = source->color_calibration;
    color.width = kW;
    color.height = kH;
    source->color = cv::Mat3b(kH, kW, cv::Vec3b(1, 2, 3));
    source->depth_calibration = color;
    source->depth_calibration.intrinsics = {100.f, 100.f, 100.f, 80.f};
    const float offset = 20.f * shift / kShifts - 10.f;
    color.intrinsics = {100.f, 100.f, 100.f + offset, 80.f + offset};

    // Isolated samples, each with its own depth.
    source->depth = cv::Mat1f(kH, kW, 0.f);
    struct Footprint {
      double x, y, sum_x = 0, sum_y = 0;
      int n = 0;
    };
    std::vector<Footprint> projected;
    for (int y = 16; y < kH - 16; y += kSpacing) {
      for (int x = 16; x < kW - 16; x += kSpacing) {
        projected.push_back({x + double{offset}, y + double{offset}});
        source->depth(y, x) = 1.f + projected.size() / 1024.f;
      }
    }
    grtmesh::app::UndistortPreprocessor cpu;
    grtmesh::InputPreprocessor gpu;
    const auto sensor = grtmesh::app::ToSensorFrame(*source);
    std::vector<grtmesh::RgbdFramePtr> frames[2];
    Require(cpu.Init({source}) && gpu.Init({sensor}), "preprocessor init");
    Require(cpu.Run({source}, frames[0]), "CPU preprocessing");
    Require(gpu.Run({sensor}, frames[1]), "GPU preprocessing");
    const float* host = frames[0][0]->depth_in_color.data();
    const float* device = frames[1][0]->depth_in_color.data();
    Require(std::equal(host, host + kW * kH, device),
            "CPU and GPU registration must be identical");
    for (int path = 0; path < 2; ++path) {
      const float* depth = path == 0 ? host : device;
      auto footprints = projected;
      for (int i = 0; i < kW * kH; ++i) {
        if (depth[i] == 0.f) continue;
        auto& f = footprints.at(std::lround((depth[i] - 1.f) * 1024.f) - 1);
        const int x = i % kW, y = i / kW;
        f.sum_x += x;
        f.sum_y += y;
        ++f.n;
        farthest = std::max({farthest, std::abs(x - f.x), std::abs(y - f.y)});
      }
      for (const Footprint& f : footprints) {
        Require(f.n > 0, "every sample must be registered");
        sum_x[path] += f.sum_x / f.n - f.x;
        sum_y[path] += f.sum_y / f.n - f.y;
      }
    }
    samples += static_cast<int>(projected.size());
  }
  std::cout << "registered sample offset (px): CPU " << sum_x[0] / samples
            << ' ' << sum_y[0] / samples << ", GPU " << sum_x[1] / samples
            << ' ' << sum_y[1] / samples << ", farthest pixel " << farthest
            << std::endl;
  for (int path = 0; path < 2; ++path) {
    Require(std::abs(sum_x[path] / samples) < 0.25 &&
                std::abs(sum_y[path] / samples) < 0.25,
            "registered depth must be centered on the projected samples");
  }
  // A pixel center and the samples it shows share one cell.
  Require(farthest < kCell + 1e-3, "samples must stay within their cell");
}

}  // namespace

int main() {
  try {
    StridedDepthRemap();
    ReuseFrameBuffers();
    RegisteredSamplesAreCentered();
    RegistrationGridBoundaries();
    ProjectAndResolveOcclusion();
    RejectInvalidInputs();
    PreprocessingErrorMessage();
    ManyToOneProjection();
    std::cout << "PASS: CPU and GPU depth preprocessing\n";
    return 0;
  } catch (const std::exception& e) {
    std::cerr << "FAIL: " << e.what() << '\n';
    return 1;
  }
}
