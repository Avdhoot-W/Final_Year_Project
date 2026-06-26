import { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { Activity, Map, BarChart2, Wind, AlertTriangle, CheckCircle, ArrowRight } from 'lucide-react';
import { getZoneAQI, getHealth, type ZoneAQIResponse, type HealthResponse } from '../services/api';
import { aqiColor, aqiBgClass, aqiHex } from '../utils/aqi';
import LoadingSpinner from '../components/LoadingSpinner';

const ZONE_DESCS: Record<string, string> = {
    Alandi: 'North Pune — Industrial Corridor',
    Bhosari: 'PCMC — Manufacturing Hub',
    Hadapsar: 'South Pune — IT & Mixed-Use',
    Central: 'Heart of the City',
};

export default function Dashboard() {
    const [zoneData, setZoneData] = useState<ZoneAQIResponse | null>(null);
    const [health, setHealth] = useState<HealthResponse | null>(null);
    const [loading, setLoading] = useState(true);

    useEffect(() => {
        Promise.all([getZoneAQI(), getHealth()])
            .then(([z, h]) => { setZoneData(z); setHealth(h); })
            .finally(() => setLoading(false));
    }, []);

    const QUICK_ACTIONS = [
        { path: '/predict', icon: Activity, label: 'Predict AQI', desc: 'Forecast Air Quality from 13 parameters with explainable SHAP.' },
        { path: '/route', icon: Map, label: 'Intelligent Routing', desc: 'Optimize paths for both speed and minimal pollutant exposure.' },
        { path: '/analytics', icon: BarChart2, label: 'Model Analytics', desc: 'Deep dive into RL learning curves and historical zone trends.' },
    ];

    return (
        <div style={{ paddingTop: 64, minHeight: '100vh', position: 'relative', overflow: 'hidden' }}>
            {/* Animated Background Orbs */}
            <div style={{
                position: 'absolute', top: '-10%', left: '-10%', width: '120%', height: '120%',
                background: 'radial-gradient(circle at 20% 30%, rgba(99,102,241,0.08) 0%, transparent 40%), radial-gradient(circle at 80% 70%, rgba(139,92,246,0.08) 0%, transparent 40%)',
                zIndex: -1, pointerEvents: 'none'
            }} />

            {/* Hero Section */}
            <section style={{
                textAlign: 'center', padding: '32px 24px 24px',
                position: 'relative', zIndex: 1
            }}>
                <div className="fade-in" style={{
                    display: 'inline-flex', alignItems: 'center', gap: 6,
                    background: 'var(--color-surface)', border: '1px solid var(--color-accent-glow)',
                    boxShadow: '0 4px 20px var(--color-accent-glow)',
                    borderRadius: 999, padding: '4px 16px', fontSize: '0.75rem', color: 'var(--color-accent)', 
                    marginBottom: 16, fontWeight: 600, letterSpacing: '0.05em', textTransform: 'uppercase'
                }}>
                    <Wind size={14} />
                    IITM Pune Data 2024–25
                </div>

                <h1 className="fade-in" style={{ fontSize: 'clamp(2rem, 5vw, 3.8rem)', fontWeight: 900, lineHeight: 1.1, marginBottom: 16, letterSpacing: '-0.02em', animationDelay: '0.1s' }}>
                    <span style={{ color: 'var(--color-text)' }}>Intelligent</span><br />
                    <span className="gradient-text">AQI Forecasting</span>
                </h1>

                <p className="fade-in" style={{ color: 'var(--color-muted)', maxWidth: 640, margin: '0 auto 24px', fontSize: '1rem', lineHeight: 1.5, animationDelay: '0.2s' }}>
                    A transparent, reinforcement-learning powered decision system that predicts pollution spikes and provides explainable routing for citizens.
                </p>

                <div className="fade-in" style={{ display: 'flex', gap: 12, justifyContent: 'center', flexWrap: 'wrap', animationDelay: '0.3s' }}>
                    <Link to="/predict" className="btn-primary pulse-glow" style={{ fontSize: '0.95rem', padding: '10px 24px', borderRadius: 10 }}>
                        Start Predicting <ArrowRight size={16} />
                    </Link>
                    <Link to="/route" style={{
                        display: 'inline-flex', alignItems: 'center', gap: 8,
                        padding: '10px 24px', borderRadius: 10, background: 'var(--glass-panel)', border: '1px solid var(--color-border)',
                        color: 'var(--color-text)', textDecoration: 'none', fontWeight: 600, fontSize: '0.95rem',
                        transition: 'all 0.3s', backdropFilter: 'blur(10px)', boxShadow: '0 4px 20px var(--overlay-light)'
                    }}
                    onMouseEnter={e => { e.currentTarget.style.borderColor = 'var(--color-muted)'; e.currentTarget.style.transform = 'translateY(-2px)' }}
                    onMouseLeave={e => { e.currentTarget.style.borderColor = 'var(--color-border)'; e.currentTarget.style.transform = 'translateY(0)' }}
                    >
                        <Map size={16} /> Plan a Route
                    </Link>
                </div>
            </section>

            {/* System Health */}
            {health && (
                <div className="fade-in" style={{ maxWidth: 1200, margin: '0 auto', padding: '0 24px 24px', animationDelay: '0.4s' }}>
                    <div className="glass" style={{
                        display: 'flex', gap: 12, flexWrap: 'wrap', justifyContent: 'center', padding: '12px', borderRadius: 12
                    }}>
                        {[
                            ['Prediction Engine', health.predictor_loaded],
                            ['RL Agent', health.rl_agent_loaded],
                            ['Network Routing', health.routing_loaded],
                        ].map(([label, ok]) => (
                            <div key={label as string} style={{
                                display: 'flex', alignItems: 'center', gap: 6,
                                padding: '6px 14px', borderRadius: 8, fontSize: '0.8rem', fontWeight: 600,
                                background: ok ? 'rgba(34,197,94,0.1)' : 'rgba(239,68,68,0.1)',
                                border: `1px solid ${ok ? 'rgba(34,197,94,0.2)' : 'rgba(239,68,68,0.2)'}`,
                                color: ok ? '#22c55e' : '#f87171',
                            }}>
                                {ok ? <CheckCircle size={14} /> : <AlertTriangle size={14} />}
                                {label as string} {ok ? 'Online' : 'Offline'}
                            </div>
                        ))}
                    </div>
                </div>
            )}

            {/* Live Zone AQI */}
            <section style={{ maxWidth: 1200, margin: '0 auto', padding: '0 24px 32px' }}>
                <div style={{ display: 'flex', alignItems: 'flex-end', justifyContent: 'space-between', marginBottom: 16 }}>
                    <div>
                        <h2 style={{ margin: 0, fontSize: '1.3rem', fontWeight: 800, letterSpacing: '-0.01em' }}>
                            Pune Live Zones
                        </h2>
                        <span style={{ fontSize: '0.85rem', color: 'var(--color-muted)', marginTop: 2, display: 'block' }}>
                            Hour {zoneData?.hour ?? '—'}:00 Average Exposures
                        </span>
                    </div>
                </div>

                {loading ? <div style={{height: 120, display: 'flex', alignItems: 'center', justifyContent: 'center'}}><LoadingSpinner message="Fetching live telemetry…" /></div> : (
                    <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(220px, 1fr))', gap: 16 }}>
                        {zoneData && Object.entries(zoneData.zone_aqi).map(([zone, info], i) => (
                            <div key={zone} className="glass fade-in" style={{ padding: '16px 20px', animationDelay: `${0.1 * i}s`, position: 'relative', overflow: 'hidden', borderRadius: 12 }}>
                                <div style={{
                                    position: 'absolute', top: 0, left: 0, width: '100%', height: 4,
                                    background: aqiHex(info.aqi), opacity: 0.8
                                }} />
                                <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'flex-start', marginBottom: 12 }}>
                                    <div>
                                        <div style={{ fontWeight: 800, fontSize: '1rem', marginBottom: 2 }}>{zone}</div>
                                        <div style={{ fontSize: '0.75rem', color: 'var(--color-muted)' }}>{ZONE_DESCS[zone] ?? zone}</div>
                                    </div>
                                    <span className={`aqi-badge ${aqiBgClass(info.category).replace('text-', 'text-opacity-90 text-')}`} style={{ background: aqiHex(info.aqi) + '20', color: aqiHex(info.aqi), borderColor: aqiHex(info.aqi) + '40', borderWidth: 1, fontSize: '0.65rem' }}>{info.category}</span>
                                </div>
                                <div style={{ display: 'flex', alignItems: 'baseline', gap: 6 }}>
                                    <span style={{ fontSize: '2.4rem', fontWeight: 900, color: aqiColor(info.aqi), lineHeight: 1, letterSpacing: '-0.03em' }}>
                                        {info.aqi}
                                    </span>
                                    <span style={{ fontSize: '0.8rem', color: 'var(--color-muted)', fontWeight: 600 }}>AQI</span>
                                </div>
                            </div>
                        ))}
                    </div>
                )}
            </section>

            {/* Quick Actions */}
            <section style={{ maxWidth: 1200, margin: '0 auto', padding: '0 24px 64px' }}>
                <h2 style={{ margin: '0 0 16px', fontSize: '1.3rem', fontWeight: 800, letterSpacing: '-0.01em' }}>Platform Features</h2>
                <div style={{ display: 'grid', gridTemplateColumns: 'repeat(auto-fit, minmax(280px, 1fr))', gap: 16 }}>
                    {QUICK_ACTIONS.map(({ path, icon: Icon, label, desc }, i) => (
                        <Link key={path} to={path} className="fade-in" style={{ textDecoration: 'none', animationDelay: `${0.1 * i}s` }}>
                            <div className="glass" style={{
                                padding: '20px', cursor: 'pointer', height: '100%',
                                display: 'flex', flexDirection: 'row', alignItems: 'center', gap: 16, borderRadius: 12
                            }}>
                                <div style={{
                                    width: 44, height: 44, borderRadius: 10, flexShrink: 0,
                                    background: 'var(--color-surface)', border: '1px solid var(--color-accent-glow)',
                                    display: 'flex', alignItems: 'center', justifyContent: 'center',
                                    boxShadow: '0 4px 15px var(--color-accent-glow)'
                                }}>
                                    <Icon size={20} color="var(--color-accent)" />
                                </div>
                                <div>
                                    <div style={{ fontWeight: 800, fontSize: '1.05rem', marginBottom: 4, color: 'var(--color-text)' }}>{label}</div>
                                    <div style={{ fontSize: '0.85rem', color: 'var(--color-muted)', lineHeight: 1.4 }}>{desc}</div>
                                </div>
                            </div>
                        </Link>
                    ))}
                </div>
            </section>
        </div>
    );
}
