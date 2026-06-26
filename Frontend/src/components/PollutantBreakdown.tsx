import { BarChart, Bar, Cell, XAxis, Tooltip, ResponsiveContainer } from 'recharts';

interface Props {
    shapValues: Record<string, number>;
    featureImportance: Record<string, number>;
}

const FEATURE_LABELS: Record<string, string> = {
    PM25: 'PM2.5', PM10: 'PM10', NO2: 'NO₂', SO2: 'SO₂',
    CO: 'CO', O3: 'O₃', Temperature: 'Temp', Humidity: 'Humidity',
    WindSpeed: 'Wind', TrafficProxy: 'Traffic', Hour: 'Hour',
    DayOfWeek: 'Day', Month: 'Month',
};

export default function PollutantBreakdown({ shapValues, featureImportance }: Props) {
    const source = Object.keys(shapValues).length > 0 ? shapValues : featureImportance;
    const isSHAP = Object.keys(shapValues).length > 0;

    const data = Object.entries(source)
        .sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]))
        .slice(0, 10)
        .map(([k, v]) => ({
            name: FEATURE_LABELS[k] ?? k,
            value: parseFloat(Math.abs(v).toFixed(4)),
            raw: v,
        }));

    return (
        <div>
            <div style={{ display: 'flex', alignItems: 'center', justifyContent: 'space-between', marginBottom: 12 }}>
                <h3 style={{ margin: 0, fontSize: '0.9rem', fontWeight: 600 }}>
                    {isSHAP ? '🧪 SHAP Feature Contributions' : '📊 Feature Importance'}
                </h3>
                {isSHAP && (
                    <span style={{ fontSize: '0.7rem', color: 'var(--color-muted)', background: 'rgba(99,102,241,0.15)', padding: '2px 8px', borderRadius: 999 }}>
                        SHAP values
                    </span>
                )}
            </div>

            <ResponsiveContainer width="100%" height={220}>
                <BarChart data={data} layout="vertical" margin={{ left: 0, right: 20, top: 0, bottom: 0 }}>
                    <XAxis type="number" hide domain={[0, 'auto']} />
                    <Tooltip
                        // eslint-disable-next-line @typescript-eslint/no-explicit-any
                        formatter={(val: any, _n: any, props: any) =>
                            [`${(props?.payload?.raw ?? val) > 0 ? '+' : ''}${Number(props?.payload?.raw ?? val).toFixed(4)}`, isSHAP ? 'SHAP' : 'Importance']
                        }
                        contentStyle={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 8, color: 'var(--color-text)' }}
                    />
                    <Bar dataKey="value" radius={[0, 6, 6, 0]} barSize={14}>
                        {data.map((entry, idx) => (
                            <Cell key={idx} fill={entry.raw >= 0 ? '#f97316' : '#6366f1'} />
                        ))}
                    </Bar>
                </BarChart>
            </ResponsiveContainer>

            {/* Top pollutant callout */}
            {data.length > 0 && (
                <p style={{ fontSize: '0.8rem', color: 'var(--color-muted)', marginTop: 8, marginBottom: 0 }}>
                    💡 <strong style={{ color: 'var(--color-text)' }}>{data[0].name}</strong> is the dominant factor (contribution: {data[0].raw > 0 ? '+' : ''}{data[0].raw.toFixed(3)}).
                </p>
            )}
        </div>
    );
}
