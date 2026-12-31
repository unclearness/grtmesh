// SPDX-License-Identifier: PolyForm-Noncommercial-1.0.0
// CMU Panoptic (Kinoptic) reconstruction: the held-out evaluation and
// free-view reconstruction entry point of the paper.

#include <cuda_profiler_api.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <ctime>
#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

#include "app/panoptic_dataset.h"
#include "app/parallel_runtime.h"
#include "app/util.h"
#include "grtmesh/grtmesh.h"

namespace {

bool ParseSkipRange(const std::string& text, uint32_t& first, uint32_t& last) {
  const char* end = text.data() + text.size();
  const auto lo = std::from_chars(text.data(), end, first);
  if (lo.ec != std::errc{} || lo.ptr == end || *lo.ptr != '-') return false;
  const auto hi = std::from_chars(lo.ptr + 1, end, last);
  return hi.ec == std::errc{} && hi.ptr == end && first <= last;
}

void PrintUsage() {
  std::cout
      << "Usage: cmu_panoptic <image_root> <data_name> <calib_dir> <out_root> "
         "[flags]\n"
         "  Reads <image_root>/<data_name>/frames/hd_NNNNNNNN/ (written by\n"
         "  python/panoptic_prepare.py) and writes the meshes to\n"
         "  <out_root>/<data_name>mesh/NNNNNN.obj (NNNNNN = HD frame number)\n"
         "\n"
         "Flags:\n"
         "  --kinect-ids <comma list>   Kinect ids used for reconstruction,\n"
         "                              e.g. 2,4,6,8,10 (held-out eval:\n"
         "                              reconstruct from even, evaluate on\n"
         "                              odd). Default: all Kinects listed in\n"
         "                              the calibration.\n"
      << grtmesh::app::kColorCorrectionUsage
      << "  --start-frame N             first HD frame (default 1)\n"
         "  --end-frame N               exclusive end HD frame\n"
         "  --max-frames N\n"
         "  --frame-stride N\n"
         "  --skip-frames A-B          omit HD frames A through B (inclusive,\n"
         "                             repeatable). Restart EMA after gaps.\n"
         "  --no-save-mesh\n"
         "  --plain                   geometry-only pipeline (no texture "
         "stages)\n"
         "  --occlusion-threshold F    absolute depth tolerance in meters "
         "(default 0.10)\n"
         "  --profile-cuda            bracket frame processing for Nsight "
         "capture\n"
         "  --save-point-cloud          also write <data_name>pc.ply (the\n"
         "                              back-projected input of each frame)\n"
         "  --volume-preset cmu-room|wide (default cmu-room)\n"
         "  --preprocess cpu|gpu        input undistortion + depth-to-color\n"
         "                              projection on the CPU (OpenMP) or\n"
         "                              the GPU, where the results stay for\n"
         "                              reconstruction; same output (default\n"
         "                              gpu)\n"
         "  --preload                   read and decode all frames into host\n"
         "                              memory before the timed loop, as if\n"
         "                              they came from the sensors\n"
         "  --serial                    preprocess each frame right before\n"
         "                              reconstructing it (no overlap with\n"
         "                              the previous frame); e2e_ms is then\n"
         "                              the per-frame latency\n"
         "  -h, --help                  print this message\n"
         "\n"
         "Environment variables:\n"
         "  NUM_KINECTS=N          use the first N Kinects {1..N} "
         "(sensor-count\n"
         "                         sweep; when set > 0 it overrides "
         "--kinect-ids)\n"
         "  VOXEL_SCALE=F          multiply the per-axis voxel count by F\n"
         "  OCCLUSION_TH_SCALE=F   occlusion threshold = F * voxel size\n"
         "  CC_TEMPORAL, CC_DUMP_GAIN_DIR, CC_TRANSFER_PROFILE\n"
         "                         same as the --color-correction-temporal /\n"
         "                         -gain-dump-dir / -profile flags\n";
}

}  // namespace

using grtmesh::FrameReport;
using grtmesh::InputPreprocessor;
using grtmesh::Mesh;
using grtmesh::Mesher;
using grtmesh::MesherParams;
using grtmesh::RgbdFrame;
using grtmesh::RgbdFramePtr;
using grtmesh::VolumeParams;
using grtmesh::app::PanopticKinopticDataset;
using grtmesh::app::preprocess_thread_count;
using grtmesh::app::SaveAsObj;
using grtmesh::app::SavePointCloud;
using grtmesh::app::SetHostThreadCount;
using grtmesh::app::SourceFramePtr;
using grtmesh::app::Stopwatch;
using grtmesh::app::TryPreprocess;
using grtmesh::app::UndistortPreprocessor;
using grtmesh::app::Zfill;
using grtmesh::tex::ColorCorrectionConfig;

const int kOtherAppsThreadsNum = 2;  // For other apps on the PC

int main(int argc, char* argv[]) try {
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--help" || a == "-h") {
      PrintUsage();
      return 0;
    }
  }
  if (argc < 5) {
    PrintUsage();
    return 1;
  }

  const std::string image_root_dir = std::string(argv[1]) + "/";
  const std::string data_name = argv[2];
  const std::string calib_dir = std::string(argv[3]) + "/";
  const std::string out_root_dir = std::string(argv[4]) + "/";

  PanopticKinopticDataset::Options dataset_options;

  // ---- Color correction + eval CLI (argv[5..]). Environment variables are
  // applied first so the flags can override them.
  ColorCorrectionConfig color_correction_config;
  grtmesh::app::ApplyColorCorrectionEnvironment(color_correction_config);
  int cli_start_frame = -1, cli_end_frame = -1, cli_max_frames = -1;
  int cli_frame_stride = 1;
  std::vector<std::pair<uint32_t, uint32_t>> skip_ranges;
  bool cli_save_mesh = true;
  bool cli_plain = false;
  bool cli_profile_cuda = false;
  float cli_occlusion_threshold = 0.10f;
  bool cli_save_point_cloud = false;
  std::string cli_volume_preset = "cmu-room";
  bool cli_gpu_preprocess = true;
  bool cli_preload = false;
  bool cli_serial = false;
  for (int i = 5; i < argc; ++i) {
    const std::string a = argv[i];
    auto next = [&]() { return std::string(argv[++i]); };
    if (grtmesh::app::ParseColorCorrectionFlag(argc, argv, i,
                                               color_correction_config)) {
      continue;
    }
    if (a == "--kinect-ids" && i + 1 < argc) {
      // Kinects used for reconstruction (empty = all in the calibration).
      // Held-out eval: --kinect-ids 2,4,6,8,10 (evaluate on the odd ones).
      dataset_options.kinect_ids = grtmesh::app::ParseIntList(next());
    } else if (a == "--start-frame" && i + 1 < argc) {
      cli_start_frame = std::stoi(next());
    } else if (a == "--end-frame" && i + 1 < argc) {
      cli_end_frame = std::stoi(next());
    } else if (a == "--max-frames" && i + 1 < argc) {
      cli_max_frames = std::stoi(next());
    } else if (a == "--frame-stride" && i + 1 < argc) {
      cli_frame_stride = std::max(1, std::stoi(next()));
    } else if (a == "--skip-frames") {
      uint32_t first = 0, last = 0;
      if (i + 1 >= argc || !ParseSkipRange(next(), first, last)) {
        std::cerr << "Expected --skip-frames A-B with 0 <= A <= B\n";
        return 1;
      }
      skip_ranges.emplace_back(first, last);
    } else if (a == "--no-save-mesh") {
      cli_save_mesh = false;
    } else if (a == "--plain") {
      cli_plain = true;
    } else if (a == "--profile-cuda") {
      cli_profile_cuda = true;
    } else if (a == "--occlusion-threshold" && i + 1 < argc) {
      cli_occlusion_threshold = std::stof(next());
    } else if (a == "--save-point-cloud") {
      cli_save_point_cloud = true;
    } else if (a == "--volume-preset" && i + 1 < argc) {
      cli_volume_preset = next();
    } else if (a == "--preprocess" && i + 1 < argc) {
      cli_gpu_preprocess = next() == "gpu";
    } else if (a == "--preload") {
      cli_preload = true;
    } else if (a == "--serial") {
      cli_serial = true;
    } else {
      std::cerr << "unknown argument: " << a << std::endl;
      PrintUsage();
      return 1;
    }
  }
  if (cli_plain) {
    color_correction_config.mode = grtmesh::tex::ColorCorrectionMode::kOff;
  }
  if (!(cli_occlusion_threshold > 0.f)) {
    std::cerr << "Occlusion threshold must be positive\n";
    return 1;
  }
  const int64_t start = cli_start_frame >= 0 ? cli_start_frame : 1;
  int64_t end = cli_end_frame >= 0 ? cli_end_frame : start + 1;
  if (cli_max_frames > 0) end = start + cli_max_frames;
  if (end <= start) {
    std::cerr << "No frames to process in [" << start << ", " << end << ")\n";
    return 1;
  }
  std::cout << "plain=" << cli_plain
            << " occlusion_threshold_m=" << cli_occlusion_threshold
            << " preprocess=" << (cli_gpu_preprocess ? "gpu" : "cpu")
            << " preload=" << cli_preload << " serial=" << cli_serial
            << std::endl;
  std::cout << "color correction: mode="
            << static_cast<int>(color_correction_config.mode)
            << " grid=" << color_correction_config.field_grid_w << "x"
            << color_correction_config.field_grid_h
            << " cpu_solve=" << color_correction_config.cpu_solve
            << " temporal_alpha=" << color_correction_config.temporal_alpha
            << std::endl;
  std::cout << "kinect ids    : ";
  if (dataset_options.kinect_ids.empty()) {
    std::cout << "all (from calibration)";
  } else {
    for (size_t k = 0; k < dataset_options.kinect_ids.size(); ++k) {
      std::cout << (k > 0 ? "," : "") << dataset_options.kinect_ids[k];
    }
  }
  std::cout << std::endl;

  std::cout << "image_root_dir: " << image_root_dir << std::endl;
  std::cout << "data_name     : " << data_name << std::endl;
  std::cout << "calib_dir     : " << calib_dir << std::endl;
  std::cout << "out_root_dir  : " << out_root_dir << std::endl;
  const std::string image_dir = image_root_dir + data_name + "/frames/";
  const std::string out_dir = out_root_dir + data_name;
  std::filesystem::create_directories(out_root_dir);
  std::filesystem::create_directories(out_dir + "mesh/");
  PanopticKinopticDataset dataset(dataset_options);
  dataset.Load(image_dir, calib_dir);

  auto now = std::chrono::system_clock::now();
  std::time_t now_c = std::chrono::system_clock::to_time_t(now);

  std::stringstream ss;
  // Timestamp used for the per-run timing log name
  ss << std::put_time(std::localtime(&now_c), "%Y%m%d_%H%M%S");

  const std::string timing_path = out_dir + ss.str() + ".csv";
  std::ofstream outputfile(timing_path);
  outputfile << "frame,all,host2device,tsdf,mc,denoise,texture,device2host,"
                "misc,texture_only,inpaint,cc_added_ms,cc_seam_before,cc_seam_"
                "after,gpu_mem_used_mb,pipeline_wall_ms,preprocess_ms,vertices,"
                "faces,occlusion_threshold_m,cc_field_solve_ms,depth_upload_ms,"
                "view_input_setup_ms,view_selection_ms,texture_adjacency_ms,"
                "inpaint_kernel_ms,sdf_truncation_band_m,voxel_size_m,"
                "decode_ms,undistort_ms,e2e_ms,prep_staging_ms,prep_upload_ms,"
                "prep_kernel_ms,download_geometry_ms,download_uv_ms,"
                "view_input_host_copy_ms,view_input_upload_ms,atlas_pack_ms,"
                "atlas_pack_wait_ms,atlas_device_assemble_ms,"
                "cc_atlas_upload_ms,cc_atlas_download_ms,"
                "atlas_final_download_ms"
             << std::endl;
  if (!outputfile) {
    std::cerr << "Cannot write timing file " << timing_path << '\n';
    return 1;
  }

  // Filter the requested HD numbers after applying stride. Keep the original
  // IDs for filenames and timings, and use dense slots for the preload arrays.
  std::vector<uint32_t> frame_ids;
  for (int64_t frame = start; frame < end; frame += cli_frame_stride) {
    const auto idx = static_cast<uint32_t>(frame);
    if (std::any_of(skip_ranges.begin(), skip_ranges.end(),
                    [idx](const auto& range) {
                      return range.first <= idx && idx <= range.second;
                    })) {
      std::cerr << "Skipping explicitly excluded HD frame " << idx << '\n';
      continue;
    }
    if (!dataset.Has(idx)) {
      const std::vector<uint32_t>& numbers = dataset.frame_numbers();
      std::cerr << "HD frame " << idx << " is not in " << image_dir
                << " (exported: " << numbers.front() << ".." << numbers.back()
                << ", " << numbers.size() << " frames)" << std::endl;
      return 1;
    }
    frame_ids.push_back(idx);
  }
  if (frame_ids.empty()) {
    std::cerr << "No frames left after exclusions\n";
    return 1;
  }

  // Input frames: read + decoded per frame, or all at once before the loop
  // (--preload) so the timed loop starts from images in host memory.
  std::vector<std::vector<SourceFramePtr>> preloaded;
  std::vector<double> preload_ms;
  std::vector<std::exception_ptr> preload_errors;  // rethrown by get_source
  if (cli_preload) {
    const int64_t count = static_cast<int64_t>(frame_ids.size());
    preloaded.resize(count);
    preload_ms.resize(count);
    preload_errors.resize(count);
    Stopwatch preload_watch;
#pragma omp parallel for schedule(dynamic) num_threads(32)
    for (int64_t k = 0; k < count; ++k) {
      Stopwatch watch;
      try {
        preloaded[k] = dataset.Get(frame_ids[k]);
      } catch (...) {
        preload_errors[k] = std::current_exception();
      }
      preload_ms[k] = watch.ElapsedMs();
    }
    std::cout << "preloaded " << count << " frames in "
              << preload_watch.ElapsedMs() / 1000.0 << " s" << std::endl;
  }
  auto get_source = [&](size_t slot, double& decode_ms) {
    if (cli_preload) {
      if (preload_errors[slot]) std::rethrow_exception(preload_errors[slot]);
      decode_ms = preload_ms[slot];
      return preloaded[slot];
    }
    Stopwatch watch;
    std::vector<SourceFramePtr> source = dataset.Get(frame_ids[slot]);
    decode_ms = watch.ElapsedMs();
    return source;
  };

  // GPU preprocessing writes into one of two device slots (the frame being
  // reconstructed and the next one), swapped together with the frames.
  UndistortPreprocessor cpu_preprocessor;
  InputPreprocessor gpu_preprocessor;
  InputPreprocessor::DeviceFrames device_slots[2];
  InputPreprocessor::DeviceFrames* device_slot = &device_slots[0];
  InputPreprocessor::DeviceFrames* next_device_slot = &device_slots[1];
  // Point cloud export needs host depth pixels. Only download them when
  // requested. The normal GPU path keeps the images on the device.
  const bool device_only = cli_gpu_preprocess && !cli_save_point_cloud;
  auto preprocess = [&](const std::vector<SourceFramePtr>& source,
                        std::vector<RgbdFramePtr>& out,
                        InputPreprocessor::DeviceFrames& device,
                        InputPreprocessor::Timing* timing) {
    if (!cli_gpu_preprocess) return cpu_preprocessor.Run(source, out);
    gpu_preprocessor.options.staging_threads = preprocess_thread_count;
    const auto sensors = grtmesh::app::ToSensorFrames(source);
    const bool ok = device_only ? gpu_preprocessor.Run(sensors, out, device)
                                : gpu_preprocessor.Run(sensors, out);
    if (timing != nullptr) *timing = gpu_preprocessor.last_timing();
    return ok;
  };
  std::vector<RgbdFramePtr> next_frames;
  std::vector<RgbdFramePtr> frames;
  std::string error;
  const auto first_step = [&]() {
    double decode_ms = 0;
    const std::vector<SourceFramePtr> source = get_source(0, decode_ms);
    if (!(cli_gpu_preprocess
              ? gpu_preprocessor.Init(grtmesh::app::ToSensorFrames(source))
              : cpu_preprocessor.Init(source))) {
      std::cerr << "Preprocessor initialization failed" << std::endl;
      return false;
    }
    return preprocess(source, next_frames, *next_device_slot, nullptr) &&
           preprocess(source, frames, *device_slot, nullptr);
  };
  if (!TryPreprocess(first_step, error)) {
    std::cerr << "Preprocessing failed for frame " << frame_ids.front() << error
              << '\n';
    return 1;
  }

  VolumeParams volume_params;
  if (cli_volume_preset == "wide") {
    volume_params.max_corner = {2.0f, 1.5f, 4.5f};
    volume_params.min_corner = {-2.0f, -1.5f, 1.5f};
    volume_params.voxel_count = {400u, 300u, 300u};
  } else {  // cmu-room
    volume_params.max_corner = {3.0f, 1.5f, 5.6f};
    volume_params.min_corner = {-2.8f, -1.2f, -0.2f};
    volume_params.voxel_count = {290u, 135u, 290u};
  }

  // Eval-only: VOXEL_SCALE multiplies the per-axis voxel count (finer grid for
  // larger values), so the runtime sweep over voxel size can be reproduced
  // without rebuilding. Voxel size = bbox / (voxel_count * VOXEL_SCALE).
  if (const char* vs = std::getenv("VOXEL_SCALE")) {
    float s = std::atof(vs);
    if (s > 0.f) {
      volume_params.voxel_count = (volume_params.voxel_count.cast<float>() * s)
                                      .array()
                                      .round()
                                      .cast<uint32_t>();
      std::cout << "VOXEL_SCALE=" << s
                << " voxel_count=" << volume_params.voxel_count.transpose()
                << std::endl;
    }
  }

  Eigen::Vector3f resolution =
      (volume_params.max_corner - volume_params.min_corner)
          .cwiseQuotient(volume_params.voxel_count.cast<float>());

  size_t gpu_free_before_init = 0, gpu_total = 0;
  cudaMemGetInfo(&gpu_free_before_init, &gpu_total);
  Mesher mesher;
  if (!mesher.Init(volume_params, frames)) {
    std::cerr << "Mesher initialization failed for frame " << frame_ids.front()
              << '\n';
    return 1;
  }
  {
    size_t gpu_free_after_init = 0, gpu_total2 = 0;
    cudaMemGetInfo(&gpu_free_after_init, &gpu_total2);
    std::cout << "GPU mem static alloc (Init): "
              << (gpu_free_before_init - gpu_free_after_init) /
                     (1024.0 * 1024.0)
              << " MB, used total: "
              << (gpu_total - gpu_free_after_init) / (1024.0 * 1024.0)
              << " MB / " << gpu_total / (1024.0 * 1024.0) << " MB"
              << std::endl;
  }

  MesherParams params;
  params.noise_removal.label_iterations = 100;
  params.noise_removal.min_component_faces = 500;
  params.noise_removal.convergence_check_interval = 10;
  // Paper-era value (commit 6476910^, 2026-03-04 measurement). A later
  // commit raised this to 100, which inflated the inpainting stage ~1.8x;
  // 5 reproduces the published 24.9 ms breakdown and the published quality.
  params.view_selection.inpaint_iterations = 5;
  params.smooth_face_normals = true;
  params.fusion.truncation_distance = resolution.minCoeff() * 4.f;
  // Fixed absolute depth tolerance (--occlusion-threshold, default 0.10 m)
  // across voxel sizes. OCCLUSION_TH_SCALE=k is the legacy override that
  // reproduces the old k * voxel_size sweeps and takes precedence.
  params.view_selection.occlusion_threshold = cli_occlusion_threshold;
  params.with_texturing = !cli_plain;
  params.build_atlas = !cli_plain;
  if (const char* oth = std::getenv("OCCLUSION_TH_SCALE")) {
    params.view_selection.occlusion_threshold =
        static_cast<float>(std::atof(oth)) * resolution.minCoeff();
  }
  params.color_correction = color_correction_config;
  if (!color_correction_config.gain_dump_dir.empty()) {
    std::filesystem::create_directories(color_correction_config.gain_dump_dir);
  }

  grtmesh::app::SetHostThreadCount(
      std::max(1u, std::thread::hardware_concurrency() - kOtherAppsThreadsNum -
                       preprocess_thread_count));
  const uint32_t stride = static_cast<uint32_t>(cli_frame_stride);
  if (cli_profile_cuda) cudaProfilerStart();
  // Reused across frames: its vectors keep their capacity, so the per-frame
  // downloads write into already-touched memory (a fresh Mesh costs ~2 ms
  // of first-touch page faults per frame on ~0.6 M-face meshes).
  Mesh mesh;
  for (size_t slot = 0; slot < frame_ids.size(); ++slot) {
    const uint32_t idx = frame_ids[slot];
    Stopwatch frame_watch;
    double prepro_time = 0, decode_time = 0, undistort_time = 0;
    double e2e_time = -1;
    InputPreprocessor::Timing gpu_timing;
    bool next_ok = true;
    std::jthread preprocess_thread;
    if (cli_serial) {
      // Latency of one frame: preprocessing + reconstruction, back to back.
      const auto step = [&]() {
        const std::vector<SourceFramePtr> source =
            get_source(slot, decode_time);
        Stopwatch undistort;
        const bool ok = preprocess(source, frames, *device_slot, &gpu_timing);
        undistort_time = undistort.ElapsedMs();
        return ok;
      };
      if (!TryPreprocess(step, error)) {
        std::cerr << "Preprocessing failed for frame " << idx << error << '\n';
        return 1;
      }
      prepro_time = undistort_time;
    } else {
      // Preprocess the next frame on another thread while this one is
      // reconstructed (decode/undistort times are those of the next frame).
      preprocess_thread = std::jthread([&]() {
        Stopwatch preprocessing;
        if (slot + 1 < frame_ids.size()) {
          const auto step = [&]() {
            const std::vector<SourceFramePtr> source =
                get_source(slot + 1, decode_time);
            Stopwatch undistort;
            const bool ok =
                preprocess(source, next_frames, *next_device_slot, &gpu_timing);
            undistort_time = undistort.ElapsedMs();
            return ok;
          };
          next_ok = TryPreprocess(step, error);
        }
        prepro_time = preprocessing.ElapsedMs();
      });
    }

    // Match a new invocation at each gap. Init resets both EMA history
    // and the diagnostic gain counter, so keep later dumps separate.
    if (slot > 0 && idx - frame_ids[slot - 1] != stride) {
      if (!mesher.Init(volume_params, frames)) {
        std::cerr << "Mesher restart failed for frame " << idx << '\n';
        return 1;
      }
      if (!color_correction_config.gain_dump_dir.empty()) {
        const auto dir =
            std::filesystem::path(color_correction_config.gain_dump_dir) /
            ("segment_" + Zfill(idx, 6));
        std::filesystem::create_directories(dir);
        params.color_correction.gain_dump_dir = dir.string();
      }
    }

    if (cli_save_point_cloud && !SavePointCloud(out_dir + "pc.ply", frames)) {
      std::cerr << "Point cloud export failed for frame " << idx << '\n';
      return 1;
    }

    FrameReport report;
    Stopwatch watch;
    const grtmesh::DeviceRgbdBatch device_images = device_slot->batch();
    const bool ok = mesher.Process(frames, params, mesh, &report,
                                   device_only ? &device_images : nullptr);
    const double all_time = watch.ElapsedMs();
    if (cli_serial) e2e_time = undistort_time + all_time;

    if (preprocess_thread.joinable()) {
      preprocess_thread.join();
      if (next_ok) {
        // Hand the preprocessed frames over without copying pixels.
        std::swap(frames, next_frames);
        std::swap(device_slot, next_device_slot);
      }
    }
    if (!ok) {
      std::cerr << "Reconstruction failed for frame " << idx << '\n';
      return 1;
    }

    if (cli_save_mesh &&
        !SaveAsObj(out_dir + "mesh/" + Zfill(idx, 6) + ".obj", mesh)) {
      std::cerr << "Mesh export failed for frame " << idx << '\n';
      return 1;
    }

    const grtmesh::StageTimings& t = report.timings;
    const double texture_all_time = t.atlas_uv_ms + t.view_selection_ms;
    const double device2host_time = t.download_geometry_ms + t.download_uv_ms;
    const double misc_time = all_time - t.upload_ms - t.fusion_ms -
                             t.marching_cubes_ms - t.noise_removal_ms -
                             texture_all_time - device2host_time;
    std::stringstream line;
    line << idx << "," << all_time << "," << t.upload_ms << "," << t.fusion_ms
         << "," << t.marching_cubes_ms << "," << t.noise_removal_ms << ","
         << texture_all_time << "," << device2host_time << "," << misc_time
         << "," << t.atlas_uv_ms << "," << t.view_selection_ms;
    std::cout << line.str() << std::endl;
    double gpu_mem_used_mb = -1.0;
    {
      size_t gpu_free_now = 0, gpu_total_now = 0;
      cudaMemGetInfo(&gpu_free_now, &gpu_total_now);
      gpu_mem_used_mb = (gpu_total_now - gpu_free_now) / (1024.0 * 1024.0);
    }
    const grtmesh::tex::ColorCorrectionStats& cc = report.color_correction;
    outputfile << line.str() << "," << cc.total_added_ms << ","
               << cc.mean_abs_seam_residual_before << ","
               << cc.mean_abs_seam_residual_after << "," << gpu_mem_used_mb
               << "," << frame_watch.ElapsedMs() << "," << prepro_time << ","
               << mesh.vertices.size() << "," << mesh.faces.size() << ","
               << params.view_selection.occlusion_threshold << ","
               << cc.field_solve_ms << "," << report.detailed.depth_upload_ms
               << "," << report.detailed.view_input_setup_ms << ","
               << report.detailed.view_selection_ms << ","
               << report.detailed.texture_adjacency_ms << ","
               << report.detailed.inpaint_kernel_ms << ","
               << *params.fusion.truncation_distance << ","
               << resolution.minCoeff() << "," << decode_time << ","
               << undistort_time << "," << e2e_time << ","
               << gpu_timing.staging_ms << "," << gpu_timing.upload_ms << ","
               << gpu_timing.kernel_ms << "," << t.download_geometry_ms << ","
               << t.download_uv_ms << ","
               << report.detailed.view_input_host_copy_ms << ","
               << report.detailed.view_input_upload_ms << ","
               << report.detailed.atlas_pack_ms << ","
               << report.detailed.atlas_pack_wait_ms << ","
               << report.detailed.atlas_device_assemble_ms << ","
               << cc.atlas_upload_ms << "," << cc.atlas_download_ms << ","
               << report.detailed.atlas_final_download_ms << std::endl;
    if (!outputfile) {
      std::cerr << "Cannot write timing file " << timing_path << '\n';
      return 1;
    }

    // Stop only after this frame's mesh and timings are saved.
    if (!next_ok) {
      std::cerr << "Preprocessing failed for frame " << frame_ids[slot + 1]
                << error << '\n';
      return 1;
    }
  }

  if (cli_profile_cuda) cudaProfilerStop();
  return 0;
} catch (const std::exception& e) {
  std::cerr << "cmu_panoptic: " << e.what() << '\n';
  return 1;
}
