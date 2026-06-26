import axios from 'axios';

const BASE = import.meta.env.VITE_API_BASE_URL ?? '/api';

const api = axios.create({ baseURL: BASE, timeout: 30000 });

/* ── Types ─────────────────────────────────────────────────── */

export interface PredictRequest {
    PM25: number;
    PM10: number;
    NO2: number;
    SO2: number;
    CO: number;
    O3: number;
    Temperature: number;
    Humidity: number;
    WindSpeed: number;
    TrafficProxy: number;
    Hour: number;
    DayOfWeek: number;
    Month: number;
}

export interface PredictResponse {
    predicted_aqi: number;
    aqi_category: string;
    advisory_action: number;
    action_label: string;
    q_values: Record<string, number>;
    rl_reasoning: string;
    shap_values: Record<string, number>;
    feature_importance: Record<string, number>;
    input_features: PredictRequest;
}

export interface RouteStats {
    path: string[];
    total_km: number;
    total_time_min: number;
    exposure_score: number;
    aqi_per_node: Record<string, number>;
}

export interface RouteResponse {
    source: string;
    destination: string;
    distance_route: RouteStats;
    exposure_route: RouteStats;
    exposure_reduction_pct: number;
    recommendation: string;
    suggested_route: string;
    zone_aqi_used: Record<string, number>;
    explanation: {
        distance_route_summary: { path: string; distance_km: number; time_min: number; exposure: number; peak_aqi: number; aqi_per_node: Record<string, number> };
        exposure_route_summary: { path: string; distance_km: number; time_min: number; exposure: number; peak_aqi: number; aqi_per_node: Record<string, number> };
        exposure_reduction_pct: number;
        suggested_route: string;
        recommendation: string;
        explanation: string;
        health_advisory: string | null;
    };
}

export interface NodeInfo {
    id: string;
    lat: number;
    lon: number;
    zone: string;
    aqi: number;
    aqi_category: string;
}

export interface HealthResponse {
    status: string;
    predictor_loaded: boolean;
    rl_agent_loaded: boolean;
    routing_loaded: boolean;
}

export interface ZoneAQIResponse {
    hour: number;
    zone_aqi: Record<string, { aqi: number; category: string }>;
}

export interface AnalyticsResponse {
    zone_hourly_aqi: Record<string, { hour: number; aqi: number }[]>;
    current_hour: number;
    current_zone_aqi: Record<string, number>;
    ml_metrics: Record<string, { MAE: number; RMSE: number; R2: number }>;
    reward_history: number[];
}

export interface MetricsResponse {
    prediction_metrics: Record<string, { MAE: number; RMSE: number; R2: number }>;
    rl_metrics: { cumulative_reward: number; avg_reward_last100: number; total_episodes: number };
}

/* ── API calls ─────────────────────────────────────────────── */

export const predictAQI = (data: PredictRequest) =>
    api.post<PredictResponse>('/predict', data).then(r => r.data);

export const getRoute = (source: string, destination: string) =>
    api.post<RouteResponse>('/route', { source, destination }).then(r => r.data);

export const getNodes = () =>
    api.get<{ nodes: NodeInfo[] }>('/nodes').then(r => r.data.nodes);

export const getGraph = () =>
    api.get('/graph').then(r => r.data);

export const getHealth = () =>
    api.get<HealthResponse>('/health').then(r => r.data);

export const getZoneAQI = () =>
    api.get<ZoneAQIResponse>('/zone-aqi').then(r => r.data);

export const getAnalytics = () =>
    api.get<AnalyticsResponse>('/analytics').then(r => r.data);

export const getMetrics = () =>
    api.get<MetricsResponse>('/metrics').then(r => r.data);

export const getRewardCurve = () =>
    api.get<{ reward_history: number[]; episodes: number }>('/reward-curve').then(r => r.data);

export const getZoneStats = () =>
    api.get('/zone-stats').then(r => r.data);

export default api;
