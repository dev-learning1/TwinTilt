#include <gtest/gtest.h>
#include <unistd.h>

#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "twintilt/io/csv_log.hpp"

using twintilt::io::CsvLog;

namespace {
std::string TempPath() {
  char path[] = "/tmp/twintilt_csv_log_XXXXXX";
  const int fd = mkstemp(path);
  if (fd >= 0) close(fd);
  return path;
}
std::string ReadAll(const std::string& path) {
  std::ifstream in(path);
  std::stringstream ss;
  ss << in.rdbuf();
  return ss.str();
}
}  // namespace

TEST(CsvLog, WritesHeaderFromTheFirstRowAndValuesWithDecimals) {
  CsvLog log;
  log.Reserve(2, 3);
  for (int r = 0; r < 2; ++r) {
    log.Add("t", 0.123456 * (r + 1), 5);
    log.Add("late", r, 0);
    log.Add("x", -1.5 * (r + 1));  // 기본 소수 4자리
    log.EndRow();
  }
  EXPECT_EQ(log.Rows(), 2u);
  EXPECT_EQ(log.Columns(), 3u);
  const std::string path = TempPath();
  log.Write(path);
  EXPECT_EQ(ReadAll(path), "t,late,x\n0.12346,0,-1.5000\n0.24691,1,-3.0000\n");
  std::remove(path.c_str());
}

TEST(CsvLog, PrintsNanAndInfAsText) {
  CsvLog log;
  log.Add("a", std::nan(""));
  log.Add("b", INFINITY);
  log.EndRow();
  const std::string path = TempPath();
  log.Write(path);
  EXPECT_EQ(ReadAll(path), "a,b\nnan,inf\n");
  std::remove(path.c_str());
}

TEST(CsvLog, RejectsRowsThatDifferFromTheFirst) {
  CsvLog log;
  log.Add("a", 1.0);
  log.Add("b", 2.0);
  log.EndRow();
  // 이름이 다르다
  log.Add("a", 1.0);
  EXPECT_THROW(log.Add("c", 2.0), std::logic_error);
}

TEST(CsvLog, RejectsMissingAndExtraColumns) {
  CsvLog log;
  log.Add("a", 1.0);
  log.Add("b", 2.0);
  log.EndRow();
  log.Add("a", 1.0);
  EXPECT_THROW(log.EndRow(), std::logic_error);  // 열이 모자란다
  CsvLog log2;
  log2.Add("a", 1.0);
  log2.EndRow();
  log2.Add("a", 1.0);
  EXPECT_THROW(log2.Add("b", 2.0), std::logic_error);  // 열이 많다
}

TEST(CsvLog, RejectsEmptyRowAndBadWrites) {
  CsvLog empty;
  EXPECT_THROW(empty.EndRow(), std::logic_error);
  EXPECT_THROW(empty.Write(TempPath()), std::logic_error);  // 기록할 행이 없다
  CsvLog log;
  log.Add("a", 1.0);
  log.EndRow();
  EXPECT_THROW(log.Write("/nonexistent_dir_xyz/out.csv"), std::runtime_error);
  log.Add("a", 2.0);  // 끝나지 않은 행이 남음
  EXPECT_THROW(log.Write(TempPath()), std::logic_error);
}
