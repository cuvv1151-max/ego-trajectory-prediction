// Plans a folder of scenes: ego_planner --runtime LIB --model MODEL --scenes FOLDER --out FOLDER [--threads N] [--rounds N]
//
// The folder holds the arrays that deploy/native.py write_scenes saves, one .npy file each. The program writes
// plans.npy (scenes, samples, 6, 2) and chosen.npy (scenes, 6, 2) in metres, and prints its planning times as JSON.
// The first round warms up and is not timed unless it is the only one.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <map>
#include <stdexcept>
#include <string>

#include "npy.hpp"
#include "planner.hpp"

namespace {

double percentile(const std::vector<double>& sorted, double share) {  // as numpy: linear between neighbours
  const double at = share*static_cast<double>(sorted.size() - 1);
  const auto low = static_cast<size_t>(at);
  const size_t high = std::min(low + 1, sorted.size() - 1);
  return sorted[low] + (at - static_cast<double>(low))*(sorted[high] - sorted[low]);
}

int run(std::map<std::string, std::string> options) {
  for (const char* name : {"runtime", "model", "scenes", "out"})
    if (options[name].empty()) throw std::invalid_argument(std::string("--") + name + " is missing");
  const int threads = options["threads"].empty() ? 1 : std::stoi(options["threads"]);
  const int rounds = options["rounds"].empty() ? 1 : std::stoi(options["rounds"]);
  const auto folder = std::filesystem::u8path(options["scenes"]);
  const auto ego = npy::load<float>(folder/"ego.npy"), times = npy::load<float>(folder/"times.npy");
  const auto speed = npy::load<float>(folder/"speed.npy"), vehicles = npy::load<float>(folder/"agents.npy");
  const auto used = npy::load<uint8_t>(folder/"agent_mask.npy"), flags = npy::load<uint8_t>(folder/"lane_flags.npy");
  const auto segments = npy::load<int32_t>(folder/"segments.npy");
  const auto pose = npy::load<double>(folder/"pose.npy");
  const auto points = npy::load<double>(folder/"points.npy"), heading = npy::load<double>(folder/"heading.npy");
  const auto noise = npy::load<float>(folder/"noise.npy");
  const ego::Segments map{points.data.data(), heading.data.data(), points.rows()};

  using Clock = std::chrono::steady_clock;
  const auto milliseconds = [](Clock::duration d) { return std::chrono::duration<double, std::milli>(d).count(); };
  const auto before = Clock::now();
  ego::Planner planner(std::filesystem::u8path(options["runtime"]), std::filesystem::u8path(options["model"]), threads);
  const double load = milliseconds(Clock::now() - before);
  const int64_t scenes = speed.rows(), size = int64_t{planner.samples()}*ego::kPlanPoints*2;
  if (noise.rows() != scenes || noise.stride() != size) throw std::invalid_argument("the noise does not fit the scenes and the model");
  std::vector<float> plans(static_cast<size_t>(scenes*size)), chosen;
  std::vector<double> spent;
  for (int round = 0; round < rounds; ++round)
    for (int64_t i = 0; i < scenes; ++i) {
      const ego::Scene scene{ego.row(i), times.row(i), speed.data[i], vehicles.row(i), used.row(i), static_cast<int>(used.stride()),
                             segments.row(i), flags.row(i), static_cast<int>(segments.stride()), pose.row(i)};
      const auto start = Clock::now();
      const int best = planner.plan(scene, map, noise.row(i), plans.data() + i*size);
      const auto end = Clock::now();
      if (round || rounds == 1) spent.push_back(milliseconds(end - start));
      if (round + 1 == rounds) {
        const float* plan = plans.data() + i*size + best*ego::kPlanPoints*2;
        chosen.insert(chosen.end(), plan, plan + ego::kPlanPoints*2);
      }
    }
  const auto out = std::filesystem::u8path(options["out"]);
  std::filesystem::create_directories(out);
  npy::save(out/"plans.npy", {scenes, planner.samples(), ego::kPlanPoints, 2}, plans);
  npy::save(out/"chosen.npy", {scenes, ego::kPlanPoints, 2}, chosen);
  if (spent.empty()) return 0;
  std::sort(spent.begin(), spent.end());
  std::printf("{\"scenes\": %lld, \"threads\": %d, \"calls\": %zu, \"load_ms\": %.1f, \"p50_ms\": %.3f, \"p95_ms\": %.3f, \"p99_ms\": %.3f}\n",
              static_cast<long long>(scenes), threads, spent.size(), load, percentile(spent, .5), percentile(spent, .95),
              percentile(spent, .99));
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    std::map<std::string, std::string> options;
    for (int i = 1; i + 1 < argc; i += 2) options[std::string(argv[i]).substr(2)] = argv[i + 1];
    return run(options);
  } catch (const std::exception& problem) {
    std::fprintf(stderr, "ego_planner: %s\n", problem.what());
    return 1;
  }
}
