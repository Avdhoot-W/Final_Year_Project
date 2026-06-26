import { RadialBarChart, RadialBar, PolarAngleAxis } from 'recharts';
import { aqiColor, aqiCategory } from '../utils/aqi';

interface AQIGaugeProps {
    aqi: number;
    size?: number;
}

export default function AQIGauge({ aqi, size = 180 }: AQIGaugeProps) {
    const capped = Math.min(aqi, 500);
    const pct = (capped / 500) * 100;
    const color = aqiColor(aqi);
    const category = aqiCategory(aqi);

    return (
        <div style={{ position: 'relative', width: size, height: size, margin: '0 auto' }}>
            <RadialBarChart
                width={size} height={size}
                innerRadius={size * 0.35} outerRadius={size * 0.48}
                startAngle={225} endAngle={-45}
                data={[{ value: pct, fill: color }]}
            >
                <PolarAngleAxis type="number" domain={[0, 100]} angleAxisId={0} tick={false} />
                <RadialBar
                    background={{ fill: 'var(--overlay-medium)' }}
                    dataKey="value"
                    cornerRadius={10}
                    angleAxisId={0}
                />
            </RadialBarChart>

            {/* Centre text */}
            <div style={{
                position: 'absolute', top: '50%', left: '50%',
                transform: 'translate(-50%, -50%)',
                textAlign: 'center', pointerEvents: 'none',
            }}>
                <div style={{
                    fontSize: size * 0.2, fontWeight: 800, lineHeight: 1,
                    color,
                    textShadow: `0 0 20px ${color}60`,
                }}>
                    {Math.round(aqi)}
                </div>
                <div style={{ fontSize: size * 0.08, color: 'var(--color-muted)', marginTop: 4 }}>AQI</div>
                <div style={{
                    fontSize: size * 0.075, fontWeight: 600,
                    color, marginTop: 2,
                }}>
                    {category}
                </div>
            </div>
        </div>
    );
}
