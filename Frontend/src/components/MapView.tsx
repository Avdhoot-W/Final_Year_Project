import { useEffect, useRef } from 'react';
import { aqiHex, aqiCategory } from '../utils/aqi';
import type { NodeInfo } from '../services/api';

interface RouteData {
    path: string[];
    aqi_per_node: Record<string, number>;
    total_time_min: number;
}

interface Props {
    nodes: NodeInfo[];
    distanceRoute: RouteData | null;
    exposureRoute: RouteData | null;
    suggestedRoute: string;
    sourceNodeId?: string;
    destNodeId?: string;
    onOsrmTimes?: (times: { distanceMin: number; exposureMin: number }) => void;
}

// IDs for singleton map

export default function MapView({ nodes, distanceRoute, exposureRoute, suggestedRoute, sourceNodeId, destNodeId, onOsrmTimes }: Props) {
    const containerRef = useRef<HTMLDivElement>(null);
    const leafletRef = useRef<Record<string, unknown> | null>(null);

    // Build lookup
    const nodeMap: Record<string, NodeInfo> = {};
    nodes.forEach(n => { nodeMap[n.id] = n; });

    const pathToLatLng = (path: string[]): [number, number][] =>
        path.filter(id => nodeMap[id]).map(id => [nodeMap[id].lat, nodeMap[id].lon] as [number, number]);

    useEffect(() => {
        if (!containerRef.current) return;
        let isMounted = true;

        // Dynamically import Leaflet to avoid SSR issues
        import('leaflet').then(L => {
            if (!isMounted) return;

            // Fix default marker icon paths broken by Vite bundling
            // @ts-expect-error type override
            delete (L.Icon.Default.prototype as Record<string, unknown>)._getIconUrl;
            L.Icon.Default.mergeOptions({
                iconRetinaUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon-2x.png',
                iconUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-icon.png',
                shadowUrl: 'https://cdnjs.cloudflare.com/ajax/libs/leaflet/1.9.4/images/marker-shadow.png',
            });

            const container = containerRef.current!;

            // Remove any stale Leaflet instance
            if ((container as unknown as { _leaflet_id?: unknown })._leaflet_id) {
                (container as unknown as { _leaflet_id?: unknown })._leaflet_id = undefined;
                while (container.firstChild) container.removeChild(container.firstChild);
            }

            const map = L.map(container, {
                center: [18.5567, 73.865],
                zoom: 12,
                zoomControl: true,
                scrollWheelZoom: false, // Disable scroll zoom so you can scroll past the map
                dragging: true, // Ensure click and hold to move works
            });

            L.tileLayer('https://{s}.google.com/vt/lyrs=m&x={x}&y={y}&z={z}', {
                maxZoom: 20,
                subdomains: ['mt0', 'mt1', 'mt2', 'mt3'],
                attribution: '&copy; Google Maps'
            }).addTo(map);

            // Store reference for cleanup
            leafletRef.current = map as unknown as Record<string, unknown>;

            // Draw nodes
            nodes.forEach(node => {
                const aqi = node.aqi ?? 100;
                const color = aqiHex(aqi);
                const cat = aqiCategory(aqi);
                const isSelected = node.id === sourceNodeId || node.id === destNodeId;

                // Standard Map Pin SVG Icon for all nodes
                const size = isSelected ? 34 : 26;
                const svgHtml = `<svg viewBox="0 0 24 24" width="${size}" height="${size}" fill="${color}" stroke="#ffffff" stroke-width="1.5">
                                   <path d="M12 2C8.13 2 5 5.13 5 9c0 5.25 7 13 7 13s7-7.75 7-13c0-3.87-3.13-7-7-7zm0 9.5c-1.38 0-2.5-1.12-2.5-2.5s1.12-2.5 2.5-2.5 2.5 1.12 2.5 2.5-1.12 2.5-2.5 2.5z"/>
                                 </svg>`;

                const customIcon = L.divIcon({
                    html: `<div style="display:flex; justify-content:center; align-items:center; filter: drop-shadow(0px 3px 4px rgba(0,0,0,0.4));">
                               ${svgHtml}
                           </div>`,
                    className: 'custom-node-marker',
                    iconSize: [size, size],
                    iconAnchor: [size / 2, size]
                });

                L.marker([node.lat, node.lon], { icon: customIcon }).addTo(map)
                    .bindPopup(`
                    <div style="font-family:sans-serif;min-width:140px">
                        <div style="font-weight:700;font-size:14px;color:${color}">${node.id}</div>
                        <div style="font-size:12px;margin-top:4px;color:#333">
                            Zone: ${node.zone}<br/>
                            AQI: <strong style="color:${color}">${Math.round(aqi)}</strong><br/>
                            Category: ${cat}
                        </div>
                    </div>
                `)
                    .bindTooltip(`<strong style="color:${color}">${node.id}</strong> — AQI ${Math.round(aqi)} (${cat})`, {
                        permanent: false, direction: 'top',
                    });
            });

            // Draw routes - fetch real road geometries from OSRM
            const distCoords = distanceRoute ? pathToLatLng(distanceRoute.path) : [];
            const expoCoords = exposureRoute ? pathToLatLng(exposureRoute.path) : [];

            const fetchOsrmData = async (coords: [number, number][]): Promise<{ coords: [number, number][], durationMin: number | null }> => {
                if (coords.length < 2) return { coords, durationMin: null };
                try {
                    const coordStr = coords.map(c => `${c[1]},${c[0]}`).join(';');
                    const res = await fetch(`https://router.project-osrm.org/route/v1/driving/${coordStr}?overview=full&geometries=geojson`);
                    if (!res.ok) return { coords, durationMin: null };
                    const data = await res.json();
                    if (data.code === 'Ok' && data.routes?.[0]) {
                        const geom = data.routes[0].geometry?.coordinates;
                        const dur = data.routes[0].duration; // in seconds
                        return {
                            coords: geom ? geom.map((c: [number, number]) => [c[1], c[0]]) : coords,
                            durationMin: dur ? dur / 60 : null
                        };
                    }
                } catch (e) {
                    console.error("OSRM Route fetch failed:", e);
                }
                return { coords, durationMin: null }; // fallback
            };

            Promise.all([
                fetchOsrmData(distCoords),
                fetchOsrmData(expoCoords)
            ]).then(([distData, expoData]) => {
                // If map was unmounted during fetch, abort
                if (!leafletRef.current) return;

                const realDistCoords = distData.coords;
                const realExpoCoords = expoData.coords;

                // Pass real driving times up to parent
                if (onOsrmTimes && (distData.durationMin !== null || expoData.durationMin !== null)) {
                    onOsrmTimes({
                        distanceMin: distData.durationMin ?? (distanceRoute?.total_time_min ?? 0),
                        exposureMin: expoData.durationMin ?? (exposureRoute?.total_time_min ?? 0),
                    });
                }

                if (realDistCoords.length > 1) {
                    const isSelected = suggestedRoute === 'distance_route' || !suggestedRoute;
                    L.polyline(realDistCoords, {
                        color: '#ef4444', weight: isSelected ? 8 : 4, opacity: 0.95,
                        dashArray: isSelected ? undefined : '10 6'
                    }).addTo(map).bindTooltip('Shortest Distance Route', { sticky: true });
                }

                if (realExpoCoords.length > 1) {
                    const isSelected = suggestedRoute === 'exposure_route';
                    L.polyline(realExpoCoords, {
                        color: '#22c55e', weight: isSelected ? 8 : 4, opacity: 0.95,
                        dashArray: isSelected ? undefined : '10 6'
                    }).addTo(map).bindTooltip('Least-Exposure Health Route', { sticky: true });
                }

                // Fit bounds
                const allCoords = [...realDistCoords, ...realExpoCoords];
                if (allCoords.length) map.fitBounds(allCoords, { padding: [40, 40] });
            });
        });

        return () => {
            isMounted = false;
            if (leafletRef.current) {
                try {
                    (leafletRef.current as unknown as { remove: () => void }).remove();
                } catch (_) { /* ignore */ }
                leafletRef.current = null;
            }
        };
        // eslint-disable-next-line react-hooks/exhaustive-deps
    }, [nodes, distanceRoute, exposureRoute, suggestedRoute]);

    return (
        <div
            ref={containerRef}
            style={{ width: '100%', height: '100%', touchAction: 'none' }}
            id="main-leaflet-map"
        />
    );
}
