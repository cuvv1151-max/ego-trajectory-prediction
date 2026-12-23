// Checks of the parts that need no model: lane geometry, the medoid and the .npy files. Run by ctest.
#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "npy.hpp"
#include "planner.hpp"

static void check(bool ok, const char* what) {
  if (ok) return;
  std::fprintf(stderr, "failed: %s\n", what);
  std::exit(1);
}

static bool near(double a, double b) { return std::abs(a - b) < 1e-6; }

int main() {
  // A segment that runs north from (100, 200), seen by an ego at (100, 190) that faces north: straight ahead.
  std::vector<double> points(2*2*ego::kLanePoints, 0.), heading(2*ego::kLanePoints, 0.);
  const double north = std::acos(-1.)/2;
  for (int p = 0; p < ego::kLanePoints; ++p) {
    points[2*(ego::kLanePoints + p)] = 100;
    points[2*(ego::kLanePoints + p) + 1] = 200 + p;
    heading[ego::kLanePoints + p] = north;
  }
  const ego::Segments map{points.data(), heading.data(), 2};
  const double pose[3] = {100, 190, north};
  std::vector<float> lane;
  ego::lane_points(map, 1, pose, lane);
  check(lane.size() == 4*ego::kLanePoints, "four values per point");
  check(near(lane[0], 10) && near(lane[1], 0) && near(lane[2], 1) && near(lane[3], 0), "first point ten metres ahead");
  check(near(lane[36], 19) && near(lane[37], 0), "last point nineteen metres ahead");
  bool refused = false;
  try {
    ego::lane_points(map, 2, pose, lane);
  } catch (const std::out_of_range&) {
    refused = true;
  }
  check(refused, "a row outside the table is refused");

  // Three constant plans at x = 0, 1 and 5: the middle one is nearest to both others.
  std::vector<float> plans(3*ego::kPlanPoints*2, 0.f);
  for (int p = 0; p < ego::kPlanPoints; ++p) {
    plans[2*(ego::kPlanPoints + p)] = 1;
    plans[2*(2*ego::kPlanPoints + p)] = 5;
  }
  check(ego::medoid(plans.data(), 3) == 1, "medoid of three plans");
  check(ego::medoid(plans.data(), 2) == 0, "a tie goes to the earlier plan");

  const auto file = std::filesystem::temp_directory_path()/"ego_planner_core_test.npy";
  npy::save<float>(file, {2, 3}, {1, 2, 3, 4, 5, 6});
  const auto back = npy::load<float>(file);
  check(back.shape == std::vector<int64_t>{2, 3} && back.row(1)[2] == 6, "an array survives the file");
  bool wrong = false;
  try {
    npy::load<double>(file);
  } catch (const std::runtime_error&) {
    wrong = true;
  }
  check(wrong, "a file of another type is refused");
  std::filesystem::remove(file);
  std::puts("all checks passed");
}
