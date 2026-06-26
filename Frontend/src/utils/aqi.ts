/** Return a CSS color variable name for any AQI value */
export function aqiColor(aqi: number): string {
    if (aqi <= 50) return 'var(--aqi-good)';
    if (aqi <= 100) return 'var(--aqi-satisfactory)';
    if (aqi <= 200) return 'var(--aqi-moderate)';
    if (aqi <= 300) return 'var(--aqi-poor)';
    if (aqi <= 400) return 'var(--aqi-very-poor)';
    return 'var(--aqi-severe)';
}

/** Return a hex colour for Leaflet (which can't use CSS vars) */
export function aqiHex(aqi: number): string {
    if (aqi <= 50) return '#22c55e';
    if (aqi <= 100) return '#84cc16';
    if (aqi <= 200) return '#eab308';
    if (aqi <= 300) return '#f97316';
    if (aqi <= 400) return '#ef4444';
    return '#7c3aed';
}

export function aqiCategory(aqi: number): string {
    if (aqi <= 50) return 'Good';
    if (aqi <= 100) return 'Satisfactory';
    if (aqi <= 200) return 'Moderate';
    if (aqi <= 300) return 'Poor';
    if (aqi <= 400) return 'Very Poor';
    return 'Severe';
}

export function aqiBgClass(category: string): string {
    const map: Record<string, string> = {
        Good: 'bg-green-500/20 text-green-400 border-green-500/30',
        Satisfactory: 'bg-lime-500/20 text-lime-400 border-lime-500/30',
        Moderate: 'bg-yellow-500/20 text-yellow-400 border-yellow-500/30',
        Poor: 'bg-orange-500/20 text-orange-400 border-orange-500/30',
        'Very Poor': 'bg-red-500/20 text-red-400 border-red-500/30',
        Severe: 'bg-purple-500/20 text-purple-400 border-purple-500/30',
    };
    return map[category] ?? 'bg-gray-500/20 text-gray-400 border-gray-500/30';
}

export const ACTION_ICONS: Record<number, string> = {
    0: '✅', 1: '⚠️', 2: '🚨', 3: '🛣️',
};

export const ACTION_COLORS: Record<number, string> = {
    0: '#22c55e', 1: '#eab308', 2: '#f97316', 3: '#ef4444',
};
