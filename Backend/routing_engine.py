"""
routing_engine.py — NetworkX-based route planner for Pune.

Two routing strategies
----------------------
Route A — Minimum Distance  : Dijkstra with weight = distance_km
Route B — Minimum Exposure  : Dijkstra with weight = avg_node_aqi × travel_time_min

The graph topology and node/edge metadata are loaded from graph_config.json
so the graph can be updated without touching this source file.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import networkx as nx
import numpy as np

try:
    from .utils import PATHS, aqi_to_category, setup_logging
except ImportError:
    from utils import PATHS, aqi_to_category, setup_logging

logger = logging.getLogger("aqi_system.routing_engine")


class RoutingEngine:
    """
    Builds and queries a weighted undirected graph of Pune areas.

    Graph construction
    ------------------
    - Nodes  : Pune localities with lat/lon and zone assignment
    - Edges  : Road segments with distance_km and travel_time_min attributes
    - AQI    : Assigned per-node from zone predictions; updated before each query

    Usage
    -----
    >>> engine = RoutingEngine()
    >>> engine.load_graph()
    >>> engine.update_zone_aqi({"Alandi": 145.0, "Bhosari": 210.0, "Hadapsar": 98.0})
    >>> result = engine.find_routes("Alandi", "Hadapsar")
    """

    def __init__(self) -> None:
        self.graph: nx.Graph = nx.Graph()
        self._node_metadata: Dict[str, Dict] = {}
        self._zone_aqi: Dict[str, float] = {}
        self._config: Dict[str, Any] = {}

    # -----------------------------------------------------------------------
    # Graph Construction
    # -----------------------------------------------------------------------

    def load_graph(self, config_path: Optional[Path] = None) -> "RoutingEngine":
        """
        Build the NetworkX graph from graph_config.json.

        Supports nodes as list [{...}] OR dict {"id": {...}}.
        Uses static AQI from config per node; exposure weights precomputed
        so routing works immediately without a live ML prediction.
        """
        path = config_path or PATHS["graph_config"]
        with open(path, "r") as f:
            self._config = json.load(f)

        raw_nodes = self._config["nodes"]
        # Handle both formats: list or dict
        node_list: list = list(raw_nodes.values()) if isinstance(raw_nodes, dict) else raw_nodes

        # Add nodes — use static AQI from config
        for node in node_list:
            nid = node["id"]
            static_aqi = float(node.get("aqi", 150.0))
            self._node_metadata[nid] = node
            self.graph.add_node(
                nid,
                lat=node["lat"],
                lon=node["lon"],
                zone=node["zone"],
                aqi=static_aqi,
            )

        # Add undirected edges
        for edge in self._config["edges"]:
            self.graph.add_edge(
                edge["u"],
                edge["v"],
                distance_km=edge["distance_km"],
                travel_time_min=edge["travel_time_min"],
                exposure=0.0,
            )

        # Pre-compute exposure weights from static AQI
        for u, v, data in self.graph.edges(data=True):
            aqi_u = self.graph.nodes[u]["aqi"]
            aqi_v = self.graph.nodes[v]["aqi"]
            data["exposure"] = ((aqi_u + aqi_v) / 2.0) * data["travel_time_min"]

        logger.info(
            "Graph loaded: %d nodes, %d edges (static AQI initialised)",
            self.graph.number_of_nodes(),
            self.graph.number_of_edges(),
        )
        return self

    def update_zone_aqi(self, zone_aqi: Dict[str, float]) -> None:
        """
        Assign AQI values to each node based on its zone.

        For the "Central" zone (Pune_Station), average all zone AQIs as a
        conservative estimate.

        Parameters
        ----------
        zone_aqi : dict  ``{zone_name: predicted_aqi}``
        """
        self._zone_aqi = zone_aqi

        # Compute Central zone AQI as average of known zones
        known_aqi_values = [v for v in zone_aqi.values() if not np.isnan(v)]
        central_aqi = float(np.mean(known_aqi_values)) if known_aqi_values else 150.0

        for node_id in self.graph.nodes:
            node_zone = self.graph.nodes[node_id]["zone"]
            if node_zone == "Central":
                aqi = central_aqi
            else:
                aqi = zone_aqi.get(node_zone, central_aqi)
            self.graph.nodes[node_id]["aqi"] = aqi

        # Recompute exposure weight for each edge
        for u, v, data in self.graph.edges(data=True):
            aqi_u = self.graph.nodes[u]["aqi"]
            aqi_v = self.graph.nodes[v]["aqi"]
            avg_aqi = (aqi_u + aqi_v) / 2.0
            data["exposure"] = avg_aqi * data["travel_time_min"]

        logger.debug("AQI and exposure weights updated for all nodes/edges.")

    # -----------------------------------------------------------------------
    # Routing
    # -----------------------------------------------------------------------

    def _get_path_stats(
        self, path: List[str], weight: str
    ) -> Dict[str, Any]:
        """
        Compute total distance, travel time, and exposure for a path.

        Parameters
        ----------
        path   : list of node IDs
        weight : edge attribute name used for routing

        Returns
        -------
        dict with distance_km, travel_time_min, exposure_score, aqi_per_node
        """
        total_distance = 0.0
        total_time     = 0.0
        total_exposure = 0.0
        aqi_per_node: Dict[str, float] = {}

        for node in path:
            aqi_per_node[node] = round(self.graph.nodes[node].get("aqi", 0.0), 2)

        for i in range(len(path) - 1):
            u, v = path[i], path[i + 1]
            edge_data = self.graph[u][v]
            total_distance += edge_data["distance_km"]
            total_time     += edge_data["travel_time_min"]
            total_exposure += edge_data["exposure"]

        return {
            "path":             path,
            "total_km":         round(total_distance, 2),
            "total_time_min":   round(total_time, 1),
            "exposure_score":   round(total_exposure, 2),
            "aqi_per_node":     aqi_per_node,
        }

    def get_shortest_distance_route(
        self, source: str, destination: str
    ) -> Optional[Dict[str, Any]]:
        """
        Compute the shortest-distance path using Dijkstra.

        Parameters
        ----------
        source, destination : str  Node IDs

        Returns
        -------
        dict with path stats, or None if no path exists.
        """
        try:
            path = nx.dijkstra_path(
                self.graph, source, destination, weight="distance_km"
            )
            return self._get_path_stats(path, "distance_km")
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            logger.error("Distance route error: %s", e)
            return None

    def get_min_exposure_route(
        self, source: str, destination: str
    ) -> Optional[Dict[str, Any]]:
        """
        Compute the minimum-AQI-exposure path using Dijkstra.

        Edge weight = (avg_AQI_of_endpoints) × travel_time_min

        Parameters
        ----------
        source, destination : str  Node IDs

        Returns
        -------
        dict with path stats, or None if no path exists.
        """
        try:
            path = nx.dijkstra_path(
                self.graph, source, destination, weight="exposure"
            )
            return self._get_path_stats(path, "exposure")
        except (nx.NetworkXNoPath, nx.NodeNotFound) as e:
            logger.error("Exposure route error: %s", e)
            return None

    # -----------------------------------------------------------------------
    # Main query method
    # -----------------------------------------------------------------------

    def find_routes(
        self,
        source: str,
        destination: str,
        zone_aqi: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Compute both Route A (distance) and Route B (exposure) and return a
        structured comparison with a health recommendation.

        Parameters
        ----------
        source, destination : str
        zone_aqi : dict, optional
            If provided, updates node AQI before routing.

        Returns
        -------
        dict
        """
        if zone_aqi is not None:
            self.update_zone_aqi(zone_aqi)

        dist_route = self.get_shortest_distance_route(source, destination)
        expo_route = self.get_min_exposure_route(source, destination)

        if dist_route is None or expo_route is None:
            return {"error": f"No path found between {source} and {destination}"}

        # Exposure reduction percentage
        d_exp = dist_route["exposure_score"]
        e_exp = expo_route["exposure_score"]
        if d_exp > 0:
            reduction_pct = round((d_exp - e_exp) / d_exp * 100, 1)
        else:
            reduction_pct = 0.0

        # Smart recommendation
        if reduction_pct >= 10:
            recommendation = (
                f"🌿 Take the Health Route — {reduction_pct}% lower pollution exposure "
                f"({round(expo_route['total_km'] - dist_route['total_km'], 1)} km extra)."
            )
            suggested = "exposure_route"
        elif reduction_pct > 0:
            recommendation = (
                f"Routes are similar. Health Route saves {reduction_pct}% exposure "
                f"with {round(expo_route['total_km'] - dist_route['total_km'], 1)} km extra."
            )
            suggested = "exposure_route"
        else:
            recommendation = (
                "Both routes have similar AQI exposure. Take the shorter route."
            )
            suggested = "distance_route"

        return {
            "source":                source,
            "destination":           destination,
            "distance_route":        dist_route,
            "exposure_route":        expo_route,
            "exposure_reduction_pct": reduction_pct,
            "recommendation":        recommendation,
            "suggested_route":       suggested,
            "zone_aqi_used":         self._zone_aqi,
        }

    # -----------------------------------------------------------------------
    # Graph info helpers
    # -----------------------------------------------------------------------

    def get_all_nodes(self) -> List[Dict[str, Any]]:
        """Return list of all node dicts with current AQI."""
        result = []
        for nid, data in self.graph.nodes(data=True):
            result.append({
                "id":   nid,
                "lat":  data["lat"],
                "lon":  data["lon"],
                "zone": data["zone"],
                "aqi":  round(data.get("aqi", 0.0), 2),
                "aqi_category": aqi_to_category(data.get("aqi", 0.0)),
            })
        return result

    def get_node_ids(self) -> List[str]:
        """Return sorted list of all node IDs."""
        return sorted(self.graph.nodes())

    def graph_to_geojson(self) -> Dict[str, Any]:
        """
        Export the graph as a GeoJSON FeatureCollection for Folium rendering.

        Returns both node markers and edge lines.
        """
        features = []
        for nid, data in self.graph.nodes(data=True):
            features.append({
                "type": "Feature",
                "geometry": {"type": "Point", "coordinates": [data["lon"], data["lat"]]},
                "properties": {
                    "id": nid, "zone": data["zone"],
                    "aqi": round(data.get("aqi", 0), 2),
                    "category": aqi_to_category(data.get("aqi", 0)),
                },
            })
        for u, v, data in self.graph.edges(data=True):
            coords = [
                [self.graph.nodes[u]["lon"], self.graph.nodes[u]["lat"]],
                [self.graph.nodes[v]["lon"], self.graph.nodes[v]["lat"]],
            ]
            features.append({
                "type": "Feature",
                "geometry": {"type": "LineString", "coordinates": coords},
                "properties": {
                    "from": u, "to": v,
                    "distance_km": data["distance_km"],
                    "travel_time_min": data["travel_time_min"],
                    "exposure": round(data.get("exposure", 0), 2),
                },
            })
        return {"type": "FeatureCollection", "features": features}
