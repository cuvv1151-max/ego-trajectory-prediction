// Reads and writes the .npy files that the program exchanges with Python: little-endian, C order.
#pragma once

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace npy {

template <typename T> inline const char* kind();
template <> inline const char* kind<float>() { return "<f4"; }
template <> inline const char* kind<double>() { return "<f8"; }
template <> inline const char* kind<int32_t>() { return "<i4"; }
template <> inline const char* kind<uint8_t>() { return "|u1"; }

template <typename T>
struct Array {
  std::vector<int64_t> shape;
  std::vector<T> data;
  int64_t rows() const { return shape.empty() ? 1 : shape[0]; }
  int64_t stride() const { return rows() ? static_cast<int64_t>(data.size())/rows() : 0; }
  const T* row(int64_t i) const { return data.data() + i*stride(); }
};

template <typename T>
Array<T> load(const std::filesystem::path& path) {
  std::ifstream file(path, std::ios::binary);
  char start[10];
  if (!file.read(start, 10) || std::string(start, 6) != "\x93NUMPY" || start[6] != 1)
    throw std::runtime_error("not a version 1 .npy file: " + path.string());
  std::string header(static_cast<uint8_t>(start[8]) + 256*static_cast<uint8_t>(start[9]), ' ');
  file.read(header.data(), static_cast<std::streamsize>(header.size()));
  if (header.find("'descr': '" + std::string(kind<T>()) + "'") == std::string::npos ||
      header.find("'fortran_order': False") == std::string::npos)
    throw std::runtime_error(path.string() + " should hold " + kind<T>() + " in C order: " + header);
  Array<T> out;
  int64_t count = 1;
  size_t at = header.find("'shape': (") + 10;
  while (header[at] != ')') {
    size_t used = 0;
    out.shape.push_back(std::stoll(header.substr(at), &used));
    count *= out.shape.back();
    at = header.find_first_not_of(", ", at + used);
  }
  out.data.resize(static_cast<size_t>(count));
  if (!file.read(reinterpret_cast<char*>(out.data.data()), static_cast<std::streamsize>(count*sizeof(T))) && count)
    throw std::runtime_error(path.string() + " ends early");
  return out;
}

template <typename T>
void save(const std::filesystem::path& path, const std::vector<int64_t>& shape, const std::vector<T>& data) {
  std::string header = "{'descr': '" + std::string(kind<T>()) + "', 'fortran_order': False, 'shape': (";
  for (const int64_t size : shape) header += std::to_string(size) + ", ";
  header += "), }";
  header.append(63 - (10 + header.size())%64, ' ');
  header += '\n';
  std::ofstream file(path, std::ios::binary);
  file.write("\x93NUMPY\x01\x00", 8);
  file.put(static_cast<char>(header.size()%256)).put(static_cast<char>(header.size()/256));
  file << header;
  file.write(reinterpret_cast<const char*>(data.data()), static_cast<std::streamsize>(data.size()*sizeof(T)));
  if (!file) throw std::runtime_error("cannot write " + path.string());
}

}  // namespace npy
