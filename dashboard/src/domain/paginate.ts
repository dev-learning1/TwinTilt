/** 목록의 한 쪽. page는 1부터이며 범위를 벗어나면 가까운 쪽으로 맞춘다. */
export function paginate<T>(items: T[], page: number, size: number) {
  const pageCount = Math.max(1, Math.ceil(items.length / size));
  const current = Math.min(Math.max(1, page), pageCount);
  return { page: current, pageCount, items: items.slice((current - 1) * size, current * size) };
}
