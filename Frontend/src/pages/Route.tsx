import { useState, useEffect, useCallback } from 'react';
import { getRoute, getNodes, type RouteResponse, type NodeInfo } from '../services/api';
import MapView from '../components/MapView';
import { aqiColor, aqiCategory } from '../utils/aqi';
import LoadingSpinner, { ErrorCard } from '../components/LoadingSpinner';
import { Navigation, ArrowRight, Leaf, Ruler, RefreshCw, RotateCcw, ArrowLeftRight } from 'lucide-react';

// ── Static fallback: mirrors graph_config.json so the map works without backend ──
const STATIC_NODES: NodeInfo[] = [
    { id: 'Alandi', lat: 18.6798, lon: 73.8996, zone: 'Alandi', aqi: 112, aqi_category: 'Moderate' },
    { id: 'Bhosari', lat: 18.6264, lon: 73.8484, zone: 'Bhosari', aqi: 126, aqi_category: 'Moderate' },
    { id: 'Pimpri', lat: 18.6279, lon: 73.7991, zone: 'Bhosari', aqi: 133, aqi_category: 'Moderate' },
    { id: 'Wakad', lat: 18.5975, lon: 73.7617, zone: 'Bhosari', aqi: 127, aqi_category: 'Moderate' },
    { id: 'Baner', lat: 18.5590, lon: 73.7879, zone: 'Bhosari', aqi: 189, aqi_category: 'Moderate' },
    { id: 'Shivajinagar', lat: 18.5304, lon: 73.8475, zone: 'Bhosari', aqi: 187, aqi_category: 'Moderate' },
    { id: 'Pune_Station', lat: 18.5285, lon: 73.8742, zone: 'Central', aqi: 64, aqi_category: 'Satisfactory' },
    { id: 'Kothrud', lat: 18.5074, lon: 73.8077, zone: 'Bhosari', aqi: 131, aqi_category: 'Moderate' },
    { id: 'Yerwada', lat: 18.5530, lon: 73.8924, zone: 'Alandi', aqi: 78, aqi_category: 'Satisfactory' },
    { id: 'Viman_Nagar', lat: 18.5679, lon: 73.9143, zone: 'Hadapsar', aqi: 64, aqi_category: 'Satisfactory' },
    { id: 'Hadapsar', lat: 18.5018, lon: 73.9393, zone: 'Hadapsar', aqi: 89, aqi_category: 'Satisfactory' },
    { id: 'Kondhwa', lat: 18.4670, lon: 73.8825, zone: 'Hadapsar', aqi: 43, aqi_category: 'Good' },
    { id: 'Hinjewadi', lat: 18.5913, lon: 73.7389, zone: 'Bhosari', aqi: 120, aqi_category: 'Moderate' },
    { id: 'Kalyani_Nagar', lat: 18.5463, lon: 73.9033, zone: 'Hadapsar', aqi: 82, aqi_category: 'Satisfactory' },
    { id: 'Kharadi', lat: 18.5515, lon: 73.9348, zone: 'Hadapsar', aqi: 95, aqi_category: 'Satisfactory' },
    { id: 'Swargate', lat: 18.5018, lon: 73.8586, zone: 'Central', aqi: 185, aqi_category: 'Moderate' },
    { id: 'Katraj', lat: 18.4529, lon: 73.8588, zone: 'Central', aqi: 150, aqi_category: 'Moderate' },
];

const selectStyle: React.CSSProperties = {
    background: 'var(--color-surface-2)',
    border: '1px solid var(--color-border)',
    borderRadius: 8,
    padding: '10px 14px',
    color: 'var(--color-text)',
    fontSize: '0.9rem',
    outline: 'none',
    width: '100%',
    cursor: 'pointer',
    appearance: 'none',
};

function AQIBadge({ aqi }: { aqi: number }) {
    const color = aqiColor(aqi);
    const cat = aqiCategory(aqi);
    return (
        <span style={{
            fontSize: '0.7rem', padding: '2px 8px', borderRadius: 999,
            background: `${color}22`, color, border: `1px solid ${color}55`,
            fontWeight: 600, whiteSpace: 'nowrap',
        }}>
            AQI {Math.round(aqi)} · {cat}
        </span>
    );
}

export default function RoutePlanner() {
    const [nodes, setNodes] = useState<NodeInfo[]>(STATIC_NODES);
    const [backendOnline, setBackendOnline] = useState(false);
    const [source, setSource] = useState('Alandi');
    const [dest, setDest] = useState('Hadapsar');
    const [result, setResult] = useState<RouteResponse | null>(null);
    const [loading, setLoading] = useState(false);
    const [error, setError] = useState<string | null>(null);

    // Dynamic OSRM travel times
    const [osrmTimes, setOsrmTimes] = useState<{ distanceMin: number; exposureMin: number } | null>(null);

    // Try to fetch live nodes from backend (non-critical; falls back to static)
    const fetchNodes = useCallback(async () => {
        try {
            const liveNodes = await getNodes();
            if (liveNodes && liveNodes.length > 0) {
                setNodes(liveNodes);
                setBackendOnline(true);
            }
        } catch {
            // Silently fall back to static nodes
        }
    }, []);

    useEffect(() => { fetchNodes(); }, [fetchNodes]);

    const handleFind = async (e: React.FormEvent) => {
        e.preventDefault();
        if (source === dest) { setError('Source and destination must be different.'); return; }
        if (!backendOnline) { setError('Backend is offline. Start FastAPI on port 8000 to calculate routes.'); return; }
        setLoading(true);
        setError(null);
        try {
            setOsrmTimes(null); // Reset OSRM times on new search
            const res = await getRoute(source, dest);
            setResult(res);
        } catch (err: unknown) {
            const detail = (err as { response?: { data?: { detail?: string } }; message?: string })
                ?.response?.data?.detail ?? (err as { message?: string })?.message ?? 'Route calculation failed';
            setError(detail);
        } finally {
            setLoading(false);
        }
    };

    const nodeIds = nodes.map(n => n.id).sort();
    const sourceNode = nodes.find(n => n.id === source);
    const destNode = nodes.find(n => n.id === dest);
    const swapRoute = () => {
        setSource(dest);
        setDest(source);
        setResult(null);
        setError(null);
        setOsrmTimes(null);
    };
    const clearRoute = () => {
        setResult(null);
        setError(null);
        setOsrmTimes(null);
    };

    return (
        <div style={{ paddingTop: 72, minHeight: '100vh', display: 'flex', flexDirection: 'column', backgroundColor: '#f9fafb' }}>

            {/* ── Top bar ─────────────────────────────────────────── */}
            <div className="bg-white border-b border-gray-200">
                <div className="max-w-[1600px] mx-auto px-4 sm:px-6 lg:px-8 py-4">
                    <form onSubmit={handleFind} className="flex flex-col lg:flex-row lg:items-center gap-4 lg:gap-8">
                        {/* Title & Status indicator */}
                        <div className="flex items-center gap-4 min-w-[180px]">
                            <div className="flex items-center gap-2 font-bold text-gray-800 text-lg">
                                <Navigation size={20} className="text-indigo-600" />
                                Route Planner
                            </div>
                            <div className={`text-xs px-2.5 py-1 rounded-full font-medium ${backendOnline ? 'bg-green-100 text-green-700' : 'bg-gray-100 text-gray-600'}`}>
                                {backendOnline ? '● Live AQI' : '● Static AQI'}
                            </div>
                        </div>

                        {/* Source & Destination Inputs */}
                        <div className="flex-1 flex flex-col sm:flex-row items-center gap-3 w-full">
                            <div className="flex-1 w-full relative">
                                <label className="text-[0.75rem] font-bold tracking-wide text-gray-500 uppercase mb-1.5 block">From</label>
                                <div className="relative">
                                    <select
                                        style={{ ...selectStyle, background: '#f9fafb', border: '1px solid #e5e7eb', color: '#1f2937', padding: '12px 14px' }}
                                        className="transition-colors focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 shadow-sm"
                                        value={source}
                                        onChange={e => setSource(e.target.value)}
                                    >
                                        {nodeIds.map(id => <option key={id} value={id}>{id.replace(/_/g, ' ')}</option>)}
                                    </select>
                                </div>
                                {sourceNode && <div className="absolute -bottom-6 left-0"><AQIBadge aqi={sourceNode.aqi} /></div>}
                            </div>

                            <ArrowRight size={20} className="text-gray-400 shrink-0 hidden sm:block mt-6" />

                            <div className="flex-1 w-full relative">
                                <label className="text-[0.75rem] font-bold tracking-wide text-gray-500 uppercase mb-1.5 block">To</label>
                                <div className="relative">
                                    <select
                                        style={{ ...selectStyle, background: '#f9fafb', border: '1px solid #e5e7eb', color: '#1f2937', padding: '12px 14px' }}
                                        className="transition-colors focus:border-indigo-500 focus:ring-1 focus:ring-indigo-500 shadow-sm"
                                        value={dest}
                                        onChange={e => setDest(e.target.value)}
                                    >
                                        {nodeIds.map(id => <option key={id} value={id}>{id.replace(/_/g, ' ')}</option>)}
                                    </select>
                                </div>
                                {destNode && <div className="absolute -bottom-6 left-0"><AQIBadge aqi={destNode.aqi} /></div>}
                            </div>
                        </div>

                        {/* Actions */}
                        <div className="flex items-center justify-end gap-3 mt-4 lg:mt-6 pt-1">
                            <button
                                type="submit"
                                className="bg-indigo-600 hover:bg-indigo-700 text-white font-medium py-2.5 px-6 rounded-lg shadow-sm transition-colors min-w-[140px]"
                                disabled={loading || !backendOnline}
                                title={backendOnline ? 'Find shortest and least-exposure routes' : 'Backend is required for route calculation'}
                            >
                                {loading ? 'Computing…' : 'Find Routes'}
                            </button>

                            <button
                                type="button"
                                onClick={swapRoute}
                                className="w-11 h-11 flex text-gray-500 items-center justify-center bg-white border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors shadow-sm"
                                title="Swap source and destination"
                            >
                                <ArrowLeftRight size={18} />
                            </button>

                            <button
                                type="button"
                                onClick={clearRoute}
                                className="w-11 h-11 flex text-gray-500 items-center justify-center bg-white border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors shadow-sm"
                                title="Clear current route"
                            >
                                <RotateCcw size={18} />
                            </button>

                            <button
                                type="button"
                                onClick={fetchNodes}
                                className="w-11 h-11 flex text-gray-500 items-center justify-center bg-white border border-gray-200 rounded-lg hover:bg-gray-50 transition-colors shadow-sm"
                                title="Refresh network"
                            >
                                <RefreshCw size={18} />
                            </button>
                        </div>
                    </form>
                </div>
            </div>

            {/* ── Main layout ────────────────────────────────────── */}
            <div className="max-w-[1600px] w-full mx-auto px-4 sm:px-6 lg:px-8 py-6 flex-1 flex flex-col lg:flex-row gap-6 h-auto lg:h-[calc(100vh-140px)]">

                {/* Map Section */}
                <div className="flex-1 bg-white rounded-xl shadow-sm border border-gray-200 overflow-hidden relative flex flex-col min-h-[400px]">
                    <MapView
                        key={`${source}-${dest}-${result ? 'result' : 'idle'}`}
                        nodes={nodes}
                        distanceRoute={result?.distance_route ?? null}
                        exposureRoute={result?.exposure_route ?? null}
                        suggestedRoute={result?.suggested_route ?? ''}
                        sourceNodeId={source}
                        destNodeId={dest}
                        onOsrmTimes={setOsrmTimes}
                    />

                    {/* Legend */}
                    <div className="absolute bottom-6 left-4 z-[1000] bg-white/95 backdrop-blur-md border border-gray-200 shadow-md rounded-xl p-4 text-xs">
                        <div className="text-gray-800 mb-2 font-bold tracking-wide text-[11px] uppercase">Route Key</div>
                        {[['#ef4444', 'Shortest Distance'], ['#22c55e', 'Least Exposure (Healthy)']].map(([color, label]) => (
                            <div key={label} className="flex items-center gap-3 mb-2.5 text-gray-700 font-bold">
                                <div style={{ width: 28, height: 5, background: color, borderRadius: 2 }} />
                                <span>{label}</span>
                            </div>
                        ))}
                        <div className="mt-4 border-t border-gray-100 pt-3">
                            <div className="text-gray-700 mb-2 font-bold tracking-wide text-[10px] uppercase">AQI Scale</div>
                            {[
                                ['#22c55e', 'Good (0–50)'], ['#84cc16', 'Satisfactory (51–100)'],
                                ['#eab308', 'Moderate (101–200)'], ['#f97316', 'Poor (201–300)'],
                                ['#ef4444', 'Very Poor (301–400)'],
                            ].map(([color, label]) => (
                                <div key={label} className="flex items-center gap-2 mb-1.5">
                                    <div className="shadow-sm" style={{ width: 10, height: 10, borderRadius: '50%', background: color }} />
                                    <span className="text-gray-600 font-medium text-[11px]">{label}</span>
                                </div>
                            ))}
                        </div>
                    </div>
                </div>

                {/* ── Side Panel ─────────────────────────────────── */}
                <div className="w-full lg:w-[350px] xl:w-[380px] flex flex-col gap-2.5 overflow-y-auto pr-1 pb-2">

                    {error && <ErrorCard message={error} />}
                    {loading && <div className="bg-white p-8 rounded-xl shadow-sm border border-gray-200"><LoadingSpinner message="Evaluating optimal routes…" /></div>}

                    {result && !loading && (
                        <>
                            {/* Health Advisory Banner */}
                            {result.explanation?.health_advisory && (
                                <div className="bg-orange-50 border border-orange-200 rounded-lg p-2.5 shadow-sm">
                                    <div className="flex items-center gap-1.5 mb-1 text-orange-700 font-bold text-[12px] uppercase tracking-wide">
                                        <Leaf size={14} /> Health Advisory
                                    </div>
                                    <p className="m-0 text-[12px] leading-snug text-orange-800 font-medium">
                                        {result.explanation.health_advisory}
                                    </p>
                                </div>
                            )}

                            {/* Recommendation banner */}
                            <div className={`rounded-lg p-2.5 border shadow-sm ${result.suggested_route === 'exposure_route'
                                ? 'bg-green-50 border-green-200' : 'bg-green-50 border-green-200'}`}>
                                <p className="m-0 text-[12px] leading-snug text-green-800 font-medium">
                                    {result.recommendation}
                                </p>
                                {result.exposure_reduction_pct > 0 && (
                                    <div className="mt-1.5">
                                        <span className="text-[10px] font-bold text-green-700 bg-green-100/80 px-2 py-0.5 rounded border border-green-300 inline-flex items-center gap-1">
                                            🌿 {result.exposure_reduction_pct}% less pollution exposure
                                        </span>
                                    </div>
                                )}
                            </div>

                            {/* Route cards */}
                            {[
                                { key: 'distance_route', label: 'Shortest Distance', icon: Ruler, color: '#ef4444', bg: 'bg-white', text: 'text-red-500', data: result.distance_route },
                                { key: 'exposure_route', label: 'Health Route', icon: Leaf, color: '#22c55e', bg: 'bg-white', text: 'text-green-500', data: result.exposure_route },
                            ].map(({ key, label, icon: Icon, color, bg, text, data }) => {
                                const suggested = result.suggested_route === key;
                                return (
                                    <div key={key} className={`relative ${bg} border ${suggested ? 'border-green-400 shadow-md ring-1 ring-green-100' : 'border-gray-200 shadow-sm'} rounded-lg p-3 overflow-hidden`}>
                                        {/* Suggested Badge */}
                                        {suggested && (
                                            <div className="absolute top-2 right-2 bg-green-500 text-white text-[9px] font-bold px-2 py-0.5 rounded-full uppercase tracking-wider shadow-sm">
                                                Best
                                            </div>
                                        )}

                                        <div className="flex items-center gap-2 mb-2 border-b border-gray-100 pb-1.5">
                                            <Icon size={14} color={color} className="opacity-90" />
                                            <span className={`font-bold text-[13px] ${text}`}>{label}</span>
                                        </div>

                                        <div className="flex justify-between px-1 mb-2.5">
                                            {[
                                                ['📏', `${data.total_km} km`, 'Distance'],
                                                ['⏱', `${osrmTimes ? Math.round(key === 'distance_route' ? osrmTimes.distanceMin : osrmTimes.exposureMin) : data.total_time_min} min`, osrmTimes ? 'Traffic' : 'Time'],
                                                ['💨', `${data.exposure_score.toFixed(0)}`, 'Exposure'],
                                            ].map(([icon, val, sub]) => (
                                                <div key={sub} className="text-center">
                                                    <div className="font-extrabold text-[15px] text-gray-800 flex items-center justify-center gap-1">
                                                        <span className="text-[12px] grayscale opacity-70">{icon}</span> {val}
                                                    </div>
                                                    <div className="text-[10px] font-bold text-gray-500 uppercase tracking-wide mt-0.5">{sub}</div>
                                                </div>
                                            ))}
                                        </div>

                                        <div className="bg-gray-50 rounded p-2">
                                            {/* Path */}
                                            <div className="text-[11px] text-gray-600 mb-1.5 leading-snug font-medium line-clamp-1 truncate" title={data.path.map(p => p.replace(/_/g, ' ')).join(' → ')}>
                                                {data.path.map(p => p.replace(/_/g, ' ')).join(' → ')}
                                            </div>
                                            {/* Per-node AQI */}
                                            <div className="flex gap-1 flex-wrap">
                                                {Object.entries(data.aqi_per_node).map(([node, aqi]) => {
                                                    const nodeColor = aqiColor(aqi as number);
                                                    return (
                                                        <span key={node} className="text-[9px] font-bold px-1.5 py-0.5 rounded shadow-sm bg-white border border-gray-100" style={{ color: nodeColor }}>
                                                            {node.substring(0, 4)} <span className="opacity-70 ml-0.5">{Math.round(aqi as number)}</span>
                                                        </span>
                                                    );
                                                })}
                                            </div>
                                        </div>
                                    </div>
                                );
                            })}
                        </>
                    )}

                    {/* Empty state */}
                    {!result && !loading && !error && (
                        <div className="bg-white border border-gray-200 rounded-xl p-8 text-center shadow-sm flex-1 flex flex-col justify-center min-h-[400px]">
                            <div className="text-5xl mb-4 grayscale opacity-40">🗺️</div>
                            <h3 className="text-lg font-bold text-gray-800 mb-2">Ready to Guide You</h3>
                            <p className="text-sm text-gray-500 leading-relaxed max-w-[250px] mx-auto">
                                Select your origin and destination above to discover the healthiest path across the city.
                            </p>
                            {!backendOnline && (
                                <div className="mt-6 bg-orange-50 text-orange-600 border border-orange-200 text-xs py-3 px-4 rounded-lg inline-block mx-auto max-w-[90%] font-medium">
                                    Backend offline. Using static mode.<br />
                                </div>
                            )}
                        </div>
                    )}
                </div>
            </div>
        </div>
    );
}
