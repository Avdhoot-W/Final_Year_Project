"""
generate_zone_stats.py — Standalone script to compute zone_stats.json.
Run from Backend/ directory.
"""
import sys, json
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent))

try:
    from .data_pipeline import DataPipeline
    from .utils import PATHS
except ImportError:
    from data_pipeline import DataPipeline
    from utils import PATHS
import numpy as np

pipeline = DataPipeline()
pipeline.load_data()
pipeline.preprocess()

df = pipeline.processed_df
zone_aqi = pipeline.get_zone_aqi_map()
print(f"Zone averages: {zone_aqi}")

zone_stats = {}
for zone in ["Alandi", "Bhosari", "Hadapsar"]:
    zone_df = df[df["Zone"] == zone]
    if zone_df.empty:
        zone_stats[zone] = {str(h): round(zone_aqi.get(zone, 150.0), 2) for h in range(24)}
    else:
        hourly = zone_df.groupby("Hour")["AQI"].mean()
        zone_stats[zone] = {}
        for h in range(24):
            zone_stats[zone][str(h)] = round(float(hourly.get(h, zone_aqi.get(zone, 150.0))), 2)

# Central = average of all 3 zones
zone_stats["Central"] = {
    str(h): round(float(np.mean([zone_stats[z][str(h)] for z in ["Alandi", "Bhosari", "Hadapsar"]])), 2)
    for h in range(24)
}

out = PATHS["zone_stats"]
with open(out, "w", encoding="utf-8") as f:
    json.dump(zone_stats, f, indent=2)

print(f"Saved zone_stats.json -> {out}")
print(f"Sample hour-12 AQI: Alandi={zone_stats['Alandi']['12']}, Bhosari={zone_stats['Bhosari']['12']}, Hadapsar={zone_stats['Hadapsar']['12']}")
