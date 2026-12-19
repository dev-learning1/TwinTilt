#pragma once

#include <string>
#include <vector>

namespace twintilt::io {

// 열 이름과 값을 한 곳에서 정하는 CSV 기록기. 첫 행에서 Add로 넣은 순서가 열 순서와 머리글이 된다.
// 열을 하나 더하려면 Add 한 줄만 고치면 된다 (머리글·값·소수 자리를 따로 맞출 필요가 없다).
class CsvLog {
 public:
  // 행 수와 열 수를 알면 값을 담을 메모리를 미리 잡아 둔다 (기록 도중 할당을 피한다)
  void Reserve(size_t rows, size_t columns);
  // 현재 행에 열 하나를 더한다. decimals는 저장할 소수 자리. 첫 행 이후에는 같은 이름·같은 순서여야 한다
  // (다르면 std::logic_error). NaN이나 inf는 그대로 nan, inf로 적힌다
  void Add(const char* name, double value, int decimals = 4);
  // 현재 행을 끝낸다. 열 수가 첫 행과 다르면 std::logic_error
  void EndRow();
  size_t Rows() const noexcept { return rows_; }
  size_t Columns() const noexcept { return names_.size(); }
  // 파일로 쓴다. 열 수가 0이거나 행을 끝내지 않은 값이 남아 있으면 std::logic_error, 파일을 못 열면 std::runtime_error
  void Write(const std::string& path) const;

 private:
  std::vector<std::string> names_;
  std::vector<int> decimals_;
  std::vector<double> values_;  // 행 순서대로 이어 붙인 값
  size_t rows_ = 0;
  size_t col_ = 0;  // 지금 행에서 채운 열 수
};

}  // namespace twintilt::io
