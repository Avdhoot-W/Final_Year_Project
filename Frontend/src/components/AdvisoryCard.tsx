import { ACTION_ICONS, ACTION_COLORS } from '../utils/aqi';

interface Props {
    action: number;
    actionLabel: string;
    qValues: Record<string, number>;
    reasoning: string;
}

const ACTION_DESCRIPTIONS: Record<number, string> = {
    0: 'Air quality is safe for all outdoor activities.',
    1: 'Sensitive groups should limit prolonged exertion outdoors.',
    2: 'Everyone should reduce outdoor activity. Wear an N95 mask.',
    3: 'Take an alternate lower-pollution route. Avoid this corridor.',
};

export default function AdvisoryCard({ action, actionLabel, qValues, reasoning }: Props) {
    const color = ACTION_COLORS[action] ?? '#6366f1';
    const icon = ACTION_ICONS[action] ?? '❓';

    const qEntries = Object.entries(qValues).sort((a, b) => b[1] - a[1]);
    const maxQ = Math.max(...qEntries.map(([, v]) => v), 0.001);

    return (
        <div>
            {/* Main advisory banner */}
            <div style={{
                background: `${color}18`, border: `1px solid ${color}44`,
                borderRadius: 12, padding: '16px 20px', marginBottom: 16,
                display: 'flex', alignItems: 'flex-start', gap: 14,
            }}>
                <div style={{
                    width: 48, height: 48, borderRadius: 12,
                    background: `${color}22`, border: `1px solid ${color}55`,
                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                    fontSize: '1.4rem', flexShrink: 0,
                }}>{icon}</div>
                <div style={{ flex: 1 }}>
                    <div style={{ display: 'flex', alignItems: 'center', gap: 8, marginBottom: 4 }}>
                        <span style={{ fontWeight: 700, color, fontSize: '0.95rem' }}>{actionLabel}</span>
                        <span style={{ fontSize: '0.7rem', color: '#94a3b8', background: 'var(--overlay-medium)', padding: '2px 8px', borderRadius: 999 }}>
                            Action {action}
                        </span>
                    </div>
                    <p style={{ margin: 0, fontSize: '0.85rem', color: 'var(--color-muted)', lineHeight: 1.5 }}>
                        {ACTION_DESCRIPTIONS[action]}
                    </p>
                </div>
            </div>

            {/* Q-value bars */}
            <div style={{ marginBottom: 14 }}>
                <p style={{ margin: '0 0 8px', fontSize: '0.78rem', color: 'var(--color-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                    Q-Values (learned policy)
                </p>
                {qEntries.map(([label, val]) => {
                    const isSelected = label === actionLabel;
                    const width = `${((val / maxQ) * 100).toFixed(1)}%`;
                    return (
                        <div key={label} style={{ marginBottom: 6 }}>
                            <div style={{ display: 'flex', justifyContent: 'space-between', marginBottom: 3, fontSize: '0.78rem' }}>
                                <span style={{ color: isSelected ? color : 'var(--color-muted)', fontWeight: isSelected ? 600 : 400 }}>
                                    {isSelected ? '▶ ' : '  '}{label}
                                </span>
                                <span style={{ color: isSelected ? color : 'var(--color-muted)', fontFamily: 'monospace', fontSize: '0.75rem' }}>
                                    {val.toFixed(4)}
                                </span>
                            </div>
                            <div style={{ height: 6, borderRadius: 3, background: 'var(--overlay-medium)', overflow: 'hidden' }}>
                                <div style={{
                                    height: '100%', width,
                                    background: isSelected ? color : 'var(--color-border)',
                                    borderRadius: 3, transition: 'width 0.6s ease',
                                }} />
                            </div>
                        </div>
                    );
                })}
            </div>

            {/* Reasoning */}
            <details style={{ marginTop: 4 }}>
                <summary style={{ fontSize: '0.78rem', color: 'var(--color-muted)', cursor: 'pointer', userSelect: 'none' }}>
                    🧠 RL Reasoning
                </summary>
                <p style={{ margin: '8px 0 0', fontSize: '0.78rem', color: '#94a3b8', lineHeight: 1.6, background: 'var(--overlay-light)', borderRadius: 8, padding: '10px 12px' }}>
                    {reasoning}
                </p>
            </details>
        </div>
    );
}
