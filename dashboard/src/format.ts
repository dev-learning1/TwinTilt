export const clamp = (value: number, low: number, high: number) =>
  Math.max(low, Math.min(high, value));

/** 부호를 항상 붙인다. 음수는 U+2212 (−)를 쓴다. */
export const signed = (value: number, digits = 1) =>
  (value >= 0 ? '+' : '−') + Math.abs(value).toFixed(digits);

export const percent = (ratio: number) => `${Math.round(ratio * 100)}%`;

export const millions = (steps: number) => `${(steps / 1e6).toFixed(2)}M`;

/** epoch 초 → "2026.12.13 17:05" */
export function dateTime(epochSec: number | null) {
  if (epochSec === null) return '-';
  const d = new Date(epochSec * 1000);
  const two = (n: number) => String(n).padStart(2, '0');
  return `${d.getFullYear()}.${two(d.getMonth() + 1)}.${two(d.getDate())} ${two(d.getHours())}:${two(d.getMinutes())}`;
}

export function duration(seconds: number) {
  if (seconds < 90) return `${Math.round(seconds)}초`;
  if (seconds < 5400) return `${Math.round(seconds / 60)}분`;
  return `${(seconds / 3600).toFixed(1)}시간`;
}

/** 축의 끝값: value 이상인 1, 2, 4, 5, 6, 8 × 10ⁿ. 1.001 같은 작은 넘침은 버린다. */
export function niceMax(value: number) {
  if (value <= 0) return 1;
  const unit = 10 ** Math.floor(Math.log10(value));
  const scaled = Math.round((value / unit) * 100) / 100;
  return ([1, 2, 4, 5, 6, 8, 10].find((k) => k >= scaled) ?? 10) * unit;
}
