interface SegmentedControlProps<K extends string> {
  label: string;
  options: Record<K, { label: string }>;
  value: K;
  onPick: (key: K) => void;
  className?: string;
}

/** 여러 값 중 하나를 고르는 버튼 묶음. */
export function SegmentedControl<K extends string>({ label, options, value, onPick, className = '' }: SegmentedControlProps<K>) {
  return (
    <div className={`segmented ${className}`} role="group" aria-label={label}>
      {(Object.keys(options) as K[]).map((key) => (
        <button key={key} type="button" className="segment" aria-pressed={key === value} onClick={() => onPick(key)}>
          {options[key].label}
        </button>
      ))}
    </div>
  );
}
