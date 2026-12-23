#include "planner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <string>

#define ORT_API_MANUAL_INIT  // the runtime is opened by path below, not linked
#include "onnxruntime_cxx_api.h"

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#else
#include <dlfcn.h>
#endif

namespace ego {
namespace {

void open_runtime(const std::filesystem::path& path) {
  static bool open = false;
  if (open) return;
  using Entry = const OrtApiBase*(ORT_API_CALL*)();
#ifdef _WIN32
  const HMODULE library = LoadLibraryExW(path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
  void* symbol = library ? reinterpret_cast<void*>(GetProcAddress(library, "OrtGetApiBase")) : nullptr;
#else
  void* library = dlopen(path.c_str(), RTLD_NOW | RTLD_LOCAL);
  void* symbol = library ? dlsym(library, "OrtGetApiBase") : nullptr;
#endif
  const OrtApi* api = symbol ? reinterpret_cast<Entry>(symbol)()->GetApi(ORT_API_VERSION) : nullptr;
  if (!api) throw std::runtime_error("no ONNX Runtime of API version " + std::to_string(ORT_API_VERSION) + " at " + path.string());
  Ort::InitApi(api);
  open = true;
}

constexpr std::array<const char*, 7> kInputs = {"ego", "times", "speed", "agents", "lanes", "lane_flags", "noise"};
constexpr const char* kOutput = "plans";
constexpr int kVehicleSize = kFrames*kVehicleFields;

}  // namespace

void lane_points(const Segments& map, int32_t row, const double* pose, std::vector<float>& out) {
  if (row < 0 || row >= map.rows) throw std::out_of_range("segment " + std::to_string(row) + " is not in the table");
  const double c = std::cos(pose[2]), s = std::sin(pose[2]);
  for (int p = 0; p < kLanePoints; ++p) {
    const int64_t at = int64_t{row}*kLanePoints + p;
    const double x = map.points[2*at] - pose[0], y = map.points[2*at + 1] - pose[1];
    const double turn = map.heading[at] - pose[2];
    for (const double value : {x*c + y*s, -x*s + y*c, std::cos(turn), std::sin(turn)}) out.push_back(static_cast<float>(value));
  }
}

int medoid(const float* plans, int samples) {
  std::vector<double> sums(samples, 0.);
  for (int i = 0; i < samples; ++i)
    for (int j = i + 1; j < samples; ++j) {
      double gap = 0;
      for (int p = 0; p < kPlanPoints; ++p) {
        const float *a = plans + 2*(i*kPlanPoints + p), *b = plans + 2*(j*kPlanPoints + p);
        gap += std::hypot(double{a[0]} - b[0], double{a[1]} - b[1]);
      }
      sums[i] += gap;
      sums[j] += gap;
    }
  return static_cast<int>(std::min_element(sums.begin(), sums.end()) - sums.begin());
}

struct Planner::Session {
  Ort::Env env{ORT_LOGGING_LEVEL_WARNING, "ego_planner"};
  Ort::MemoryInfo memory = Ort::MemoryInfo::CreateCpu(OrtArenaAllocator, OrtMemTypeDefault);
  Ort::Session session{nullptr};

  Ort::Value tensor(const float* data, std::vector<int64_t> shape) const {
    size_t count = 1;
    for (const int64_t size : shape) count *= static_cast<size_t>(size);
    return Ort::Value::CreateTensor<float>(memory, const_cast<float*>(data), count, shape.data(), shape.size());
  }
};

Planner::Planner(const std::filesystem::path& runtime, const std::filesystem::path& model, int threads) {
  open_runtime(runtime);
  session_ = std::make_unique<Session>();
  Ort::SessionOptions options;
  options.SetIntraOpNumThreads(threads);
  options.SetInterOpNumThreads(1);
  options.SetGraphOptimizationLevel(ORT_ENABLE_ALL);
  session_->session = Ort::Session(session_->env, model.c_str(), options);
  samples_ = static_cast<int>(session_->session.GetOutputTypeInfo(0).GetTensorTypeAndShapeInfo().GetShape().at(0));
  if (samples_ < 1) throw std::runtime_error("the model does not fix its number of samples");
  vehicles_.reserve(64*kVehicleSize);  // never without storage, so an empty tensor still has an address
  lanes_.reserve(256*kLanePoints*4);
  flags_.reserve(256*kFlags);
}

Planner::~Planner() = default;

int Planner::plan(const Scene& scene, const Segments& map, const float* noise, float* plans) {
  vehicles_.clear();
  lanes_.clear();
  flags_.clear();
  for (int i = 0; i < scene.vehicle_slots; ++i)
    if (scene.vehicle_used[i])
      vehicles_.insert(vehicles_.end(), scene.vehicles + i*kVehicleSize, scene.vehicles + (i + 1)*kVehicleSize);
  for (int i = 0; i < scene.lane_slots; ++i)
    if (scene.segments[i] >= 0) {
      lane_points(map, scene.segments[i], scene.pose, lanes_);
      flags_.insert(flags_.end(), scene.flags + i*kFlags, scene.flags + (i + 1)*kFlags);
    }
  const auto vehicles = static_cast<int64_t>(vehicles_.size()/kVehicleSize), lanes = static_cast<int64_t>(flags_.size()/kFlags);
  const std::array<Ort::Value, 7> inputs = {
      session_->tensor(scene.ego, {kFrames, 4}),
      session_->tensor(scene.times, {kFrames}),
      session_->tensor(&scene.speed, {1}),
      session_->tensor(vehicles_.data(), {vehicles, kFrames, kVehicleFields}),
      session_->tensor(lanes_.data(), {lanes, kLanePoints, 4}),
      session_->tensor(flags_.data(), {lanes, kFlags}),
      session_->tensor(noise, {samples_, kPlanPoints, 2})};
  Ort::Value output = session_->tensor(plans, {samples_, kPlanPoints, 2});
  session_->session.Run(Ort::RunOptions{nullptr}, kInputs.data(), inputs.data(), inputs.size(), &kOutput, &output, 1);
  return medoid(plans, samples_);
}

}  // namespace ego
