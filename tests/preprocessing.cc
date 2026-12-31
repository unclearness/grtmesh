// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
#include <algorithm>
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
  for (int y = 15; y <= 17; ++y) {
    for (int x = 15; x <= 17; ++x) {
      expected[y * 20 + x] = expected[(y - 9) * 20 + x] = 1.f;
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
  source->color_calibration.intrinsics = {1.f, 1.f, 11.f, 11.f};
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

  // All valid samples project within 0.25 px of (11,11), hence to
  // cell (4,4).
  std::vector<float> expected(20 * 20, 0.f);
  for (int y = 12; y <= 14; ++y) {
    for (int x = 12; x <= 14; ++x) expected[y * 20 + x] = nearest;
  }
  // A lost update is a matter of timing, so repeat.
  CheckBoth(source, expected, 64);
}

}  // namespace

int main() {
  try {
    StridedDepthRemap();
    ReuseFrameBuffers();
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
