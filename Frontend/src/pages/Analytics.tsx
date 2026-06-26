import { useEffect, useState } from 'react';
import {
    Bar,
    BarChart,
    CartesianGrid,
    Cell,
    Legend,
    Line,
    LineChart,
    ResponsiveContainer,
    Tooltip,
    XAxis,
    YAxis,
} from 'recharts';
import { RefreshCw } from 'lucide-react';
import { getAnalytics, type AnalyticsResponse } from '../services/api';
import LoadingSpinner, { ErrorCard } from '../components/LoadingSpinner';

const ZONE_COLORS: Record<string, string> = {
    Alandi: '#818cf8',
    Bhosari: '#34d399',
    Hadapsar: '#fb923c',
    Central: '#94a3b8',
};

export default function Analytics() {
    const [data, setData] = useState<AnalyticsResponse | null>(null);
    const [loading, setLoading] = useState(true);
    const [error, setError] = useState<string | null>(null);

    const loadAnalytics = () => {
        setLoading(true);
        setError(null);
        getAnalytics()
            .then(setData)
            .catch(err => setError(err?.response?.data?.detail ?? 'Failed to load analytics'))
            .finally(() => setLoading(false));
    };

    useEffect(() => {
        loadAnalytics();
    }, []);

    if (loading && !data) {
        return <div style={{ paddingTop: 100, textAlign: 'center' }}><LoadingSpinner message="Loading analytics..." size={40} /></div>;
    }

    if (error && !data) {
        return <div style={{ paddingTop: 100, maxWidth: 600, margin: '0 auto', padding: 24 }}><ErrorCard message={error} /></div>;
    }

    const zones = Object.keys(data?.zone_hourly_aqi ?? {});
    const hourlyRows: { hour: string;[k: string]: string | number }[] =
        Array.from({ length: 24 }, (_, h) => {
            const row: { hour: string;[k: string]: string | number } = { hour: `${h}:00` };
            zones.forEach(z => {
                const entry = data?.zone_hourly_aqi[z]?.find(d => d.hour === h);
                row[z] = entry?.aqi ?? 0;
            });
            return row;
        });

    const rewardData = (data?.reward_history ?? []).map((v, i) => ({ episode: i + 1, reward: v }));
    const mlEntries = Object.entries(data?.ml_metrics ?? {});
    const currentZoneRows = zones.map(z => ({ zone: z, aqi: data?.current_zone_aqi?.[z] ?? 0 }));

    return (
        <div style={{ paddingTop: 80, minHeight: '100vh', maxWidth: 1200, margin: '0 auto', padding: '80px 24px 60px' }}>
            <div style={{ marginBottom: 32, display: 'flex', justifyContent: 'space-between', alignItems: 'center', gap: 16, flexWrap: 'wrap' }}>
                <div>
                    <h1 style={{ margin: '0 0 8px', fontSize: '1.6rem', fontWeight: 800 }}>Analytics Dashboard</h1>
                    <p style={{ margin: 0, color: 'var(--color-muted)', fontSize: '0.9rem' }}>
                        Zone AQI trends, RL training convergence, and model performance.
                    </p>
                </div>
                <button type="button" className="btn-primary" onClick={loadAnalytics} disabled={loading} style={{ padding: '9px 14px' }}>
                    <RefreshCw size={15} /> Refresh
                </button>
            </div>

            {error && <div style={{ marginBottom: 16 }}><ErrorCard message={error} /></div>}

            <div className="glass" style={{ padding: 24, marginBottom: 24 }}>
                <h2 style={{ margin: '0 0 20px', fontSize: '1rem', fontWeight: 700 }}>Zone Hourly AQI (24h Profile)</h2>
                <ResponsiveContainer width="100%" height={280}>
                    <LineChart data={hourlyRows} margin={{ left: 0, right: 20, top: 10, bottom: 0 }}>
                        <CartesianGrid strokeDasharray="3 3" stroke="rgba(255,255,255,0.07)" />
                        <XAxis dataKey="hour" tick={{ fill: '#94a3b8', fontSize: 11 }} interval={3} />
                        <YAxis tick={{ fill: '#94a3b8', fontSize: 11 }} domain={['auto', 'auto']} />
                        <Tooltip
                            contentStyle={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 8, color: 'var(--color-text)' }}
                            formatter={(val) => [`${Math.round(Number(val))} AQI`]}
                        />
                        <Legend wrapperStyle={{ color: '#94a3b8', fontSize: 12 }} />
                        {zones.map(z => (
                            <Line key={z} type="monotone" dataKey={z} stroke={ZONE_COLORS[z] ?? '#818cf8'} strokeWidth={2.5} dot={false} />
                        ))}
                    </LineChart>
                </ResponsiveContainer>
                <p style={{ margin: '12px 0 0', fontSize: '0.78rem', color: 'var(--color-muted)' }}>
                    Hourly mean AQI from Pune IITM monitoring stations. Current hour: {data?.current_hour ?? '--'}:00.
                </p>
            </div>

            <div className="flex flex-col lg:flex-row gap-6 mb-6">
                <div className="glass flex-1 p-5 sm:p-6 w-full lg:w-1/2">
                    <h2 style={{ margin: '0 0 20px', fontSize: '1rem', fontWeight: 700 }}>RL Agent Reward Convergence</h2>
                    {rewardData.length > 0 ? (
                        <>
                            <ResponsiveContainer width="100%" height={220}>
                                <LineChart data={rewardData} margin={{ left: 0, right: 10, top: 5, bottom: 0 }}>
                                    <CartesianGrid strokeDasharray="3 3" stroke="var(--color-border)" />
                                    <XAxis dataKey="episode" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                                    <YAxis tick={{ fill: '#94a3b8', fontSize: 10 }} />
                                    <Tooltip contentStyle={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 8, color: 'var(--color-text)' }} formatter={(v) => [Number(v).toFixed(1), 'Reward']} />
                                    <Line type="monotone" dataKey="reward" stroke="#6366f1" strokeWidth={2} dot={false} />
                                </LineChart>
                            </ResponsiveContainer>
                            <p style={{ margin: '10px 0 0', fontSize: '0.75rem', color: 'var(--color-muted)' }}>
                                Q-learning with epsilon-greedy exploration learns CPCB-aligned advisory decisions.
                            </p>
                        </>
                    ) : (
                        <div style={{ color: 'var(--color-muted)', fontSize: '0.85rem', paddingTop: 20 }}>Reward history is not available.</div>
                    )}
                </div>

                <div className="glass flex-1 p-5 sm:p-6 w-full lg:w-1/2">
                    <h2 style={{ margin: '0 0 20px', fontSize: '1rem', fontWeight: 700 }}>ML Model Performance</h2>
                    {mlEntries.length > 0 ? (
                        <>
                            <div className="overflow-x-auto">
                                <table style={{ width: '100%', minWidth: 350, borderCollapse: 'collapse', fontSize: '0.85rem' }}>
                                    <thead>
                                        <tr style={{ borderBottom: '1px solid var(--color-border)' }}>
                                            {['Model', 'MAE', 'RMSE', 'R2'].map(h => (
                                                <th key={h} style={{ padding: '6px 10px', textAlign: 'left', color: 'var(--color-muted)', fontWeight: 600, fontSize: '0.75rem', textTransform: 'uppercase' }}>{h}</th>
                                            ))}
                                        </tr>
                                    </thead>
                                    <tbody>
                                        {mlEntries.map(([name, m]) => (
                                            <tr key={name} style={{ borderBottom: '1px solid var(--overlay-medium)' }}>
                                                <td style={{ padding: '10px 10px', fontWeight: 600 }}>{name}</td>
                                                <td style={{ padding: '10px 10px', color: '#34d399', fontFamily: 'monospace' }}>{m.MAE.toFixed(3)}</td>
                                                <td style={{ padding: '10px 10px', color: '#fb923c', fontFamily: 'monospace' }}>{m.RMSE.toFixed(3)}</td>
                                                <td style={{ padding: '10px 10px', color: '#818cf8', fontFamily: 'monospace' }}>{m.R2.toFixed(4)}</td>
                                            </tr>
                                        ))}
                                    </tbody>
                                </table>
                            </div>
                            <p style={{ margin: '12px 0 0', fontSize: '0.75rem', color: 'var(--color-muted)' }}>
                                Lower MAE/RMSE is better. Higher R2 is better. The lowest-RMSE model is used by /predict.
                            </p>
                        </>
                    ) : (
                        <div style={{ color: 'var(--color-muted)', fontSize: '0.85rem' }}>Metrics are not available. Run backend training first.</div>
                    )}

                    {zones.length > 0 && (
                        <div style={{ marginTop: 20 }}>
                            <p style={{ margin: '0 0 10px', fontSize: '0.78rem', color: 'var(--color-muted)', fontWeight: 600 }}>
                                Current Zone AQI Comparison ({data?.current_hour ?? '--'}:00)
                            </p>
                            <ResponsiveContainer width="100%" height={110}>
                                <BarChart data={currentZoneRows} margin={{ left: 0, right: 0, top: 0, bottom: 0 }}>
                                    <XAxis dataKey="zone" tick={{ fill: '#94a3b8', fontSize: 10 }} />
                                    <YAxis hide />
                                    <Tooltip contentStyle={{ background: 'var(--color-surface)', border: '1px solid var(--color-border)', borderRadius: 8, color: 'var(--color-text)' }} formatter={(v) => [`${Math.round(Number(v))} AQI`]} />
                                    <Bar dataKey="aqi" radius={[6, 6, 0, 0]}>
                                        {currentZoneRows.map((row, i) => <Cell key={i} fill={ZONE_COLORS[row.zone] ?? '#818cf8'} />)}
                                    </Bar>
                                </BarChart>
                            </ResponsiveContainer>
                        </div>
                    )}
                </div>
            </div>

            <div className="glass" style={{ padding: '20px 24px' }}>
                <h2 style={{ margin: '0 0 16px', fontSize: '0.9rem', fontWeight: 600, color: 'var(--color-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>System Architecture</h2>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(200px, 1fr))', gap: 16 }}>
                    {[
                        { title: 'ML Model', desc: 'Random Forest is compared with Linear Regression. The best RMSE model is served.' },
                        { title: 'RL Agent', desc: 'Tabular Q-learning maps AQI state to advisory action.' },
                        { title: 'Explainability', desc: 'SHAP estimates feature contribution for prediction results.' },
                        { title: 'Routing', desc: 'NetworkX Dijkstra compares shortest distance and minimum AQI exposure.' },
                    ].map(({ title, desc }) => (
                        <div key={title} style={{ padding: '14px 16px', background: 'var(--overlay-light)', borderRadius: 8, border: '1px solid var(--color-border)' }}>
                            <div style={{ fontWeight: 700, marginBottom: 6, fontSize: '0.88rem' }}>{title}</div>
                            <div style={{ fontSize: '0.78rem', color: 'var(--color-muted)', lineHeight: 1.6 }}>{desc}</div>
                        </div>
                    ))}
                </div>
            </div>
        </div>
    );
}
