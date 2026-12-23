// The diffusion planner outside Python: one scene in, sixteen sampled plans and their medoid out.
#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <vector>

namespace ego {

constexpr int kFrames = 5, kVehicleFields = 7, kLanePoints = 10, kFlags = 4, kPlanPoints = 6;

// One scene as src/datasets/scene_context.py builds it. Empty slots are skipped wherever they stand.
struct Scene {
  const float* ego;             // kFrames x 4: x, y, cos, sin in the current ego frame
  const float* times;           // kFrames, seconds
  float speed;                  // m/s
  const float* vehicles;        // vehicle_slots x kFrames x kVehicleFields
  const uint8_t* vehicle_used;  // vehicle_slots
  int vehicle_slots;
  const int32_t* segments;      // lane_slots rows of the segment table, negative where empty
  const uint8_t* flags;         // lane_slots x kFlags: connector, red, green, on route
  int lane_slots;
  const double* pose;           // ego x, y and heading in the map frame
};

// The lane segments of one city in the map frame.
struct Segments {
  const double* points;   // rows x kLanePoints x 2
  const double* heading;  // rows x kLanePoints
  int64_t rows;
};

// Appends one segment's points in the ego frame: x, y, cos and sin of the heading difference.
void lane_points(const Segments& map, int32_t row, const double* pose, std::vector<float>& out);

// The sample with the smallest summed mean point distance to the others; the earlier one of a tie.
int medoid(const float* plans, int samples);

class Planner {
 public:
  // runtime is the ONNX Runtime library, opened when the first planner is made; model an ONNX file of deploy/graph.py.
  Planner(const std::filesystem::path& runtime, const std::filesystem::path& model, int threads);
  ~Planner();

  int samples() const { return samples_; }

  // Writes samples() x kPlanPoints x 2 positions in metres to plans and returns the index of the medoid.
  // noise holds the same number of standard normal values. Not safe for two threads at once.
  int plan(const Scene& scene, const Segments& map, const float* noise, float* plans);

 private:
  struct Session;
  std::unique_ptr<Session> session_;
  int samples_ = 0;
  std::vector<float> vehicles_, lanes_, flags_;
};

}  // namespace ego
