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
// 지연 측정용 에코: PC가 "P<번호>\n"을 보내면 보드가 "P<번호>\t<받은 시각 us>\t<보낼 시각 us>\r\n"을 한 줄 돌려준다.
// 시각은 위 t_us와 같은 보드 시계다. PC는 왕복 시간 - (보낼 - 받은)을 반으로 나눠 USB 한쪽 방향 지연을 얻고,
// 보드와 PC 시계의 어긋남(offset)도 구한다. 줄 형식이 다른(P로 시작) 줄이라 센서 줄 파서는 버린다.
//
// 필터 지연 측정용 설정 명령: "F<자이로><가속도>\n" (숫자 한 자리씩). 센서 내부 저역통과 필터 대역폭을 바꾸고
// "F<자이로><가속도>\t<자이로 설정 레지스터>\t<가속도 설정 레지스터>\r\n"로 읽어 되돌려 준다 (쓴 값이 맞는지 확인용).
//   자이로 0=12100 Hz(필터 끔) 1=360 2=200 3=51(기본) 4=24      가속도 0=1210 Hz(필터 끔) 1=470 2=246 3=50(기본) 4=24
// 설정은 보드를 다시 켜면 기본(33)으로 돌아간다.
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

// 센서 레지스터 직접 읽기·쓰기 (라이브러리 함수는 private이라 같은 순서로 직접 한다: 뱅크 선택 후 접근)
static void SelectBank(uint8_t bank) {
  digitalWrite(BDPIN_SPI_CS_IMU, LOW);
  SPI_IMU.transfer(ICM20648_REG_BANK_SEL);
  SPI_IMU.transfer(bank << 4);
  digitalWrite(BDPIN_SPI_CS_IMU, HIGH);
}
static void WriteReg(uint16_t addr, uint8_t value) {
  SelectBank(addr >> 7);
  digitalWrite(BDPIN_SPI_CS_IMU, LOW);
  SPI_IMU.transfer((uint8_t)(addr & 0x7F));
  SPI_IMU.transfer(value);
  digitalWrite(BDPIN_SPI_CS_IMU, HIGH);
}
static uint8_t ReadReg(uint16_t addr) {
  SelectBank(addr >> 7);
  digitalWrite(BDPIN_SPI_CS_IMU, LOW);
  SPI_IMU.transfer((uint8_t)(0x80 | (addr & 0x7F)));
  uint8_t value = SPI_IMU.transfer((uint8_t)0);
  digitalWrite(BDPIN_SPI_CS_IMU, HIGH);
  return value;
}
static const uint8_t GYRO_BW[5] = {ICM20648_GYRO_BW_12100HZ, ICM20648_GYRO_BW_360HZ, ICM20648_GYRO_BW_200HZ,
                                   ICM20648_GYRO_BW_51HZ, ICM20648_GYRO_BW_24HZ};
static const uint8_t ACC_BW[5] = {ICM20648_ACCEL_BW_1210HZ, ICM20648_ACCEL_BW_470HZ, ICM20648_ACCEL_BW_246HZ,
                                  ICM20648_ACCEL_BW_50HZ, ICM20648_ACCEL_BW_24HZ};

// PC가 보낸 에코 요청을 읽고, 한 줄이 끝나면 바로 답한다
static void HandleEcho() {
  static char cmd[24];
  static uint8_t n = 0;
  while (Serial.available() > 0) {
    int c = Serial.read();
    uint32_t t_rx = micros();
    if (c == '\n') {
      cmd[n] = 0;
      if (n > 0 && cmd[0] == 'P') {
        char out[64];
        uint32_t t_tx = micros();
        int m = snprintf(out, sizeof(out), "%s\t%lu\t%lu\r\n", cmd, (unsigned long)t_rx, (unsigned long)t_tx);
        if (m > 0) Serial.write((const uint8_t*)out, m);
      }
      if (n == 3 && cmd[0] == 'F' && cmd[1] >= '0' && cmd[1] <= '4' && cmd[2] >= '0' && cmd[2] <= '4') {
        WriteReg(ICM20648_REG_GYRO_CONFIG_1, ICM20648_GYRO_FULLSCALE_2000DPS | GYRO_BW[cmd[1] - '0']);
        WriteReg(ICM20648_REG_ACCEL_CONFIG, ICM20648_ACCEL_FULLSCALE_2G | ACC_BW[cmd[2] - '0']);
        char out[48];
        int m = snprintf(out, sizeof(out), "%s\t%u\t%u\r\n", cmd, (unsigned)ReadReg(ICM20648_REG_GYRO_CONFIG_1),
                         (unsigned)ReadReg(ICM20648_REG_ACCEL_CONFIG));
        if (m > 0) Serial.write((const uint8_t*)out, m);
      }
      n = 0;
    } else if (c != '\r' && n < sizeof(cmd) - 1) {
      cmd[n++] = (char)c;
    }
  }
}

void loop() {
  static uint32_t t_print = 0, t_led = 0, t_prev_update = 0, max_gap = 0;
  static uint8_t led = 0;

  HandleEcho();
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