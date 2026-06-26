import { useState } from 'react';
import { RotateCcw, Send } from 'lucide-react';
import { predictAQI, type PredictRequest, type PredictResponse } from '../services/api';
import AQIGauge from '../components/AQIGauge';
import PollutantBreakdown from '../components/PollutantBreakdown';
import AdvisoryCard from '../components/AdvisoryCard';
import LoadingSpinner, { ErrorCard } from '../components/LoadingSpinner';
import { aqiBgClass } from '../utils/aqi';

const DEFAULTS: PredictRequest = {
    PM25: 80, PM10: 120, NO2: 40, SO2: 15, CO: 2.1, O3: 55,
    Temperature: 28, Humidity: 65, WindSpeed: 2.5,
    TrafficProxy: 0.7, Hour: 9, DayOfWeek: 1, Month: 3,
};

const PRESETS: { label: string; data: PredictRequest }[] = [
    { label: 'Morning traffic', data: { PM25: 95, PM10: 155, NO2: 58, SO2: 18, CO: 2.6, O3: 48, Temperature: 29, Humidity: 62, WindSpeed: 1.8, TrafficProxy: 0.9, Hour: 9, DayOfWeek: 1, Month: 3 } },
    { label: 'Clean afternoon', data: { PM25: 28, PM10: 55, NO2: 22, SO2: 8, CO: 0.7, O3: 42, Temperature: 31, Humidity: 48, WindSpeed: 4.2, TrafficProxy: 0.3, Hour: 14, DayOfWeek: 3, Month: 8 } },
    { label: 'Winter evening', data: { PM25: 145, PM10: 230, NO2: 76, SO2: 25, CO: 3.5, O3: 35, Temperature: 21, Humidity: 72, WindSpeed: 1.1, TrafficProxy: 0.85, Hour: 19, DayOfWeek: 5, Month: 12 } },
];

const FIELD_META: { key: keyof PredictRequest; label: string; unit: string; min: number; max: number; step: number }[] = [
    { key: 'PM25', label: 'PM2.5', unit: 'ug/m3', min: 0, max: 500, step: 0.5 },
    { key: 'PM10', label: 'PM10', unit: 'ug/m3', min: 0, max: 600, step: 0.5 },
    { key: 'NO2', label: 'NO2', unit: 'ug/m3', min: 0, max: 400, step: 0.5 },
    { key: 'SO2', label: 'SO2', unit: 'ug/m3', min: 0, max: 300, step: 0.5 },
    { key: 'CO', label: 'CO', unit: 'mg/m3', min: 0, max: 50, step: 0.1 },
    { key: 'O3', label: 'Ozone', unit: 'ug/m3', min: 0, max: 400, step: 0.5 },
    { key: 'Temperature', label: 'Temperature', unit: 'C', min: -5, max: 50, step: 0.1 },
    { key: 'Humidity', label: 'Humidity', unit: '%', min: 0, max: 100, step: 1 },
    { key: 'WindSpeed', label: 'Wind Speed', unit: 'm/s', min: 0, max: 30, step: 0.1 },
    { key: 'TrafficProxy', label: 'Traffic', unit: '0-1', min: 0, max: 1, step: 0.05 },
    { key: 'Hour', label: 'Hour', unit: '0-23', min: 0, max: 23, step: 1 },
    { key: 'DayOfWeek', label: 'Day of Week', unit: '0=Mon', min: 0, max: 6, step: 1 },
    { key: 'Month', label: 'Month', unit: '1-12', min: 1, max: 12, step: 1 },
];

export default function Predict() {
    const [form, setForm] = useState<PredictRequest>(DEFAULTS);
    const [result, setResult] = useState<PredictResponse | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    const handleChange = (key: keyof PredictRequest, val: string) => {
        setForm(prev => ({ ...prev, [key]: parseFloat(val) || 0 }));
    };

    const handleSubmit = async (e: React.FormEvent) => {
        e.preventDefault();
        setLoading(true);
        setError(null);
        setResult(null);
        try {
            const res = await predictAQI(form);
            setResult(res);
        } catch (err: unknown) {
            setError((err as { response?: { data?: { detail?: string } }; message?: string })?.response?.data?.detail ?? (err as { message?: string })?.message ?? 'Prediction failed');
        } finally {
            setLoading(false);
        }
    };

    return (
        <div style={{ paddingTop: 80, minHeight: '100vh', maxWidth: 1200, margin: '0 auto', padding: '80px 24px 60px' }}>
            <div style={{ marginBottom: 32 }}>
                <h1 style={{ margin: '0 0 8px', fontSize: '1.6rem', fontWeight: 800 }}>AQI Prediction</h1>
                <p style={{ margin: 0, color: 'var(--color-muted)', fontSize: '0.9rem' }}>
                    Enter pollutant concentrations to get ML prediction, RL advisory, and SHAP explanations.
                </p>
            </div>

            <div className="grid grid-cols-1 lg:grid-cols-[380px_1fr] gap-6 items-start">
                <form onSubmit={handleSubmit} style={{ display: 'flex', flexDirection: 'column', gap: 16 }}>
                    <div className="glass" style={{ padding: 24 }}>
                        <h2 style={{ margin: '0 0 16px', fontSize: '0.9rem', fontWeight: 600, color: 'var(--color-muted)', textTransform: 'uppercase', letterSpacing: '0.05em' }}>
                            Input Parameters
                        </h2>
                        <div style={{ display: 'flex', gap: 8, flexWrap: 'wrap', marginBottom: 16 }}>
                            {PRESETS.map(preset => (
                                <button
                                    key={preset.label}
                                    type="button"
                                    onClick={() => { setForm(preset.data); setResult(null); setError(null); }}
                                    style={{ border: '1px solid var(--color-border)', background: 'var(--overlay-light)', color: 'var(--color-text)', borderRadius: 8, padding: '6px 10px', fontSize: '0.75rem', fontWeight: 600 }}
                                >
                                    {preset.label}
                                </button>
                            ))}
                            <button
                                type="button"
                                onClick={() => { setForm(DEFAULTS); setResult(null); setError(null); }}
                                style={{ border: '1px solid var(--color-border)', background: 'transparent', color: 'var(--color-muted)', borderRadius: 8, padding: '6px 10px', fontSize: '0.75rem', fontWeight: 600, display: 'inline-flex', alignItems: 'center', gap: 6 }}
                            >
                                <RotateCcw size={13} /> Reset
                            </button>
                        </div>
                        <div className="grid grid-cols-1 sm:grid-cols-2 gap-3">
                            {FIELD_META.map(({ key, label, unit, min, max, step }) => (
                                <div key={key}>
                                    <label style={{ display: 'block', fontSize: '0.75rem', color: 'var(--color-muted)', marginBottom: 4, fontWeight: 500 }}>
                                        {label} <span style={{ color: '#4b5563' }}>({unit})</span>
                                    </label>
                                    <input
                                        type="number"
                                        className="input-field"
                                        value={form[key]}
                                        min={min}
                                        max={max}
                                        step={step}
                                        onChange={e => handleChange(key, e.target.value)}
                                        required
                                    />
                                </div>
                            ))}
                        </div>
                    </div>

                    <button type="submit" className="btn-primary" disabled={loading} style={{ width: '100%', justifyContent: 'center', padding: 13 }}>
                        {loading ? 'Predicting...' : <><Send size={15} /> Predict AQI</>}
                    </button>
                </form>

                <div style={{ display: 'flex', flexDirection: 'column', gap: 20 }}>
                    {loading && <LoadingSpinner message="Running Random Forest and Q-learning..." />}
                    {error && <ErrorCard message={error} />}

                    {result && (
                        <>
                            <div className="glass fade-in" style={{ padding: '28px 24px', textAlign: 'center' }}>
                                <AQIGauge aqi={result.predicted_aqi} size={200} />
                                <div style={{ marginTop: 16 }}>
                                    <span className={`aqi-badge border ${aqiBgClass(result.aqi_category)}`} style={{ fontSize: '0.85rem', padding: '5px 16px' }}>
                                        {result.aqi_category}
                                    </span>
                                </div>
                                <p style={{ color: 'var(--color-muted)', fontSize: '0.82rem', marginTop: 12 }}>
                                    Predicted by <strong style={{ color: 'var(--color-text)' }}>Random Forest Regressor</strong>, trained on Pune IITM 2024-25.
                                </p>
                            </div>

                            <div className="glass fade-in" style={{ padding: 24 }}>
                                <h2 style={{ margin: '0 0 16px', fontSize: '0.9rem', fontWeight: 600 }}>RL Advisory</h2>
                                <AdvisoryCard
                                    action={result.advisory_action}
                                    actionLabel={result.action_label}
                                    qValues={result.q_values}
                                    reasoning={result.rl_reasoning}
                                />
                            </div>

                            <div className="glass fade-in" style={{ padding: 24 }}>
                                <PollutantBreakdown
                                    shapValues={result.shap_values}
                                    featureImportance={result.feature_importance}
                                />
                            </div>
                        </>
                    )}

                    {!result && !loading && !error && (
                        <div className="glass" style={{ padding: 40, textAlign: 'center', color: 'var(--color-muted)' }}>
                            <p style={{ margin: 0, fontSize: '0.9rem' }}>Use a preset or enter values, then click <strong style={{ color: 'var(--color-text)' }}>Predict AQI</strong>.</p>
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}
