interface PagerProps {
  label: string;
  page: number;
  pageCount: number;
  onPick: (page: number) => void;
}

/** 이전·번호·다음 버튼. 한 쪽뿐이면 그리지 않는다. */
export function Pager({ label, page, pageCount, onPick }: PagerProps) {
  if (pageCount <= 1) return null;
  const button = (text: string, target: number, current = false, disabled = false) => (
    <button key={text} type="button" className="segment" aria-current={current ? 'page' : undefined} disabled={disabled} onClick={() => onPick(target)}>
      {text}
    </button>
  );
  return (
    <nav className="segmented pager" aria-label={label}>
      {button('이전', page - 1, false, page === 1)}
      {Array.from({ length: pageCount }, (_, i) => button(String(i + 1), i + 1, i + 1 === page))}
      {button('다음', page + 1, false, page === pageCount)}
    </nav>
  );
}
