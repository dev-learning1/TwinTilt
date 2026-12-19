// OpenCR 보드의 IMU(ICM20648, 6축)를 시리얼로 내보낸다. 판 아래에 붙여 판 기울기를 얻는 용도다.
//
// 한 줄(탭으로 구분, 줄 끝 \r\n):
//   t_us  roll  pitch  yaw  ax  ay  az  gx  gy  gz  max_gap_us
//   t_us        보드 시계 [us] (32비트, 71분마다 한 바퀴 돎)
//   roll/pitch/yaw  보드 안 Madgwick 필터가 낸 각도 [0.01 deg] (정수). 100으로 나누면 deg. yaw는 6축이라 기준이 없어 흘러간다 (쓰지 않는다)
//   ax ay az    가속도 원값. 정격 ±2 g → 16384 LSB/g
//   gx gy gz    자이로 원값. 정격 ±2000 dps → 16.384 LSB/dps. 보드가 켜질 때 잰 영점이 이미 빠져 있지 않다 (원값)
//   max_gap_us  지난 줄 이후 IMU 갱신 사이의 가장 긴 간격 [us]. 보드 안 필터는 이 간격으로 적분하므로
//               크게 튀면(수 ms 이상) 각도가 튄다. 각도가 튀는 원인을 가리는 진단용이다
//
// 켜진 뒤 5초 안에 자이로 영점을 잰다. 그동안 판을 움직이지 말 것.
#include <IMU.h>
#include <math.h>
// 주의: OpenCR의 작은 printf는 %f를 지원하지 않을 수 있어 각도를 정수로 내보낸다

static const uint32_t IMU_HZ = 200;       // 센서 읽기·필터 갱신 주기
static const uint32_t PRINT_MS = 10;      // 내보내는 주기 (100 Hz)

cIMU IMU;

void setup() {
  Serial.begin(115200);
  IMU.begin(IMU_HZ);
  pinMode(13, OUTPUT);
}

void loop() {
  static uint32_t t_print = 0, t_led = 0, t_prev_update = 0, max_gap = 0;
  static uint8_t led = 0;

  if (IMU.update() > 0) {
    uint32_t now = micros();
    if (t_prev_update != 0) {
      uint32_t gap = now - t_prev_update;
      if (gap > max_gap) max_gap = gap;
    }
    t_prev_update = now;
  }

  if (millis() - t_led >= 500) {
    t_led = millis();
    digitalWrite(13, led);
    led ^= 1;
  }

  if (millis() - t_print >= PRINT_MS) {
    t_print = millis();
    char line[160];
    int n = snprintf(line, sizeof(line), "%lu\t%ld\t%ld\t%ld\t%d\t%d\t%d\t%d\t%d\t%d\t%lu\r\n",
                     (unsigned long)micros(), lroundf(IMU.rpy[0] * 100.0f), lroundf(IMU.rpy[1] * 100.0f),
                     lroundf(IMU.rpy[2] * 100.0f),
                     IMU.accRaw[0], IMU.accRaw[1], IMU.accRaw[2],
                     IMU.gyroRaw[0], IMU.gyroRaw[1], IMU.gyroRaw[2], (unsigned long)max_gap);
    if (n > 0) Serial.write((const uint8_t*)line, n);
    max_gap = 0;
  }
}