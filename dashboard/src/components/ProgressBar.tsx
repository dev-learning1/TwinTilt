export function ProgressBar({ label, value, max, tone = 'ink' }: { label: string; value: number; max: number; tone?: string }) {
  return (
    <div className="progress" role="progressbar" aria-label={label} aria-valuemin={0} aria-valuemax={max} aria-valuenow={Number(value.toFixed(1))}>
      <div className={`progress-fill ${tone}`} style={{ width: `${(value / max) * 100}%` }} />
    </div>
  );
}
