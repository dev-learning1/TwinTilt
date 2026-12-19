#include "twintilt/io/csv_log.hpp"

#include <cstdio>
#include <memory>
#include <stdexcept>

namespace twintilt::io {

void CsvLog::Reserve(size_t rows, size_t columns) { values_.reserve(rows * columns); }

void CsvLog::Add(const char* name, double value, int decimals) {
  if (rows_ == 0) {
    names_.emplace_back(name);
    decimals_.push_back(decimals);
  } else {
    if (col_ >= names_.size() || names_[col_] != name || decimals_[col_] != decimals) {
      throw std::logic_error(std::string("CSV 열이 첫 행과 다릅니다: ") + name);
    }
  }
  values_.push_back(value);
  ++col_;
}

void CsvLog::EndRow() {
  if (rows_ > 0 && col_ != names_.size()) throw std::logic_error("CSV 행의 열 수가 첫 행과 다릅니다");
  if (rows_ == 0 && col_ == 0) throw std::logic_error("빈 행입니다");
  ++rows_;
  col_ = 0;
}

void CsvLog::Write(const std::string& path) const {
  if (names_.empty() || col_ != 0) throw std::logic_error("기록할 행이 없거나 끝나지 않은 행이 있습니다");
  std::unique_ptr<FILE, int (*)(FILE*)> f(std::fopen(path.c_str(), "w"), &std::fclose);
  if (!f) throw std::runtime_error("파일을 열지 못했습니다: " + path);
  for (size_t c = 0; c < names_.size(); ++c) std::fprintf(f.get(), "%s%s", c ? "," : "", names_[c].c_str());
  std::fprintf(f.get(), "\n");
  for (size_t r = 0; r < rows_; ++r) {
    for (size_t c = 0; c < names_.size(); ++c) {
      std::fprintf(f.get(), "%s%.*f", c ? "," : "", decimals_[c], values_[r * names_.size() + c]);
    }
    std::fprintf(f.get(), "\n");
  }
}

}  // namespace twintilt::io
