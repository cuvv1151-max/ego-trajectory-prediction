// A plain C interface to the planner, for Python's ctypes (deploy/native.py). Errors come back as text.
#include <algorithm>
#include <cstring>
#include <exception>
#include <string>

#include "planner.hpp"

#ifdef _WIN32
#define EGO_API extern "C" __declspec(dllexport)
#else
#define EGO_API extern "C" __attribute__((visibility("default")))
#endif

namespace {

template <typename Work, typename Result>
Result guarded(char* error, int size, Result failed, Work work) {
  try {
    return work();
  } catch (const std::exception& problem) {
    const std::string text = problem.what();
    const size_t length = std::min(text.size(), static_cast<size_t>(size - 1));
    std::memcpy(error, text.data(), length);
    error[length] = 0;
    return failed;
  }
}

}  // namespace

EGO_API ego::Planner* ego_planner_open(const char* runtime, const char* model, int threads, char* error, int size) {
  return guarded(error, size, static_cast<ego::Planner*>(nullptr), [&] {
    return new ego::Planner(std::filesystem::u8path(runtime), std::filesystem::u8path(model), threads);
  });
}

EGO_API int ego_planner_samples(const ego::Planner* planner) { return planner->samples(); }

EGO_API int ego_planner_plan(ego::Planner* planner, const ego::Scene* scene, const ego::Segments* map, const float* noise,
                             float* plans, char* error, int size) {
  return guarded(error, size, -1, [&] { return planner->plan(*scene, *map, noise, plans); });
}

EGO_API void ego_planner_close(ego::Planner* planner) { delete planner; }
