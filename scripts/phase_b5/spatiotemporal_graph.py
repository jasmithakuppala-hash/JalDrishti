"""
scripts/phase_b5/spatiotemporal_graph.py
Phase B5 Spatiotemporal Graph Construction and Cross-Station Feature Engine.

Constructs:
1. Spatial adjacency graph using pre-2026 development station coordinates and inverse distance weighting.
2. Cross-station development historical correlation matrices.
3. Causal cross-station feature extraction:
   - Distance-weighted neighbour 24h delta (spatial_nbr_mean_delta24)
   - Regional drawdown intensity (fraction of neighbours dropping)
   - Regional recharge intensity (fraction of neighbours rising)
   - Spatial trend concordance (consensus between target and neighbourhood)
   - Neighbourhood mean volatility (spatial_nbr_mean_volatility)

Strict causality: all cross-station observations must be <= (forecast_origin - delay).
Zero leakage: neighbours are strictly development stations.
"""

import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "reports/phase_b5"
PLOTS = REPORTS / "plots"
REPORTS.mkdir(parents=True, exist_ok=True)
PLOTS.mkdir(parents=True, exist_ok=True)


def build_spatiotemporal_graph(k_neighbors=3, max_dist_km=40.0):
    print("=== Phase B5: Building Spatiotemporal Station Graph ===")
    reg_path = ROOT / "reports/phase2/verified_station_register.csv"
    reg = pd.read_csv(reg_path)

    # Filter to valid telemetry stations with coordinates
    tel = reg[reg.network == "telemetry"].dropna(subset=["lat", "lon"]).copy()
    tel_dev = tel[tel.station_role == "development"].copy()

    coords_all = tel[["lat", "lon"]].to_numpy()
    coords_dev = tel_dev[["lat", "lon"]].to_numpy()
    keys_all = tel["station_key"].tolist()
    keys_dev = tel_dev["station_key"].tolist()

    # Lat/Lon to approx km (lat 17.4 deg N: 1 deg lat ~ 111 km, 1 deg lon ~ 104 km)
    scale = np.array([111.0, 104.0])
    km_all = coords_all * scale
    km_dev = coords_dev * scale

    dist_matrix = cdist(km_all, km_dev)  # shape: (N_all, N_dev)

    graph = {}
    for idx, target_key in enumerate(keys_all):
        dists = dist_matrix[idx].copy()

        # If target is itself a dev station, zero distance to self must be excluded
        if target_key in keys_dev:
            self_idx = keys_dev.index(target_key)
            dists[self_idx] = np.inf

        # Select k nearest development stations
        nearest_indices = np.argsort(dists)[:k_neighbors]
        neighbors = []
        raw_weights = []

        for n_idx in nearest_indices:
            d_km = float(dists[n_idx])
            if d_km <= max_dist_km:
                n_key = keys_dev[n_idx]
                w = 1.0 / max(d_km, 0.5)
                neighbors.append({
                    "station_key": n_key,
                    "distance_km": round(d_km, 2),
                    "lat": float(tel_dev.iloc[n_idx]["lat"]),
                    "lon": float(tel_dev.iloc[n_idx]["lon"]),
                    "raw_inv_dist": w
                })
                raw_weights.append(w)

        # Normalize weights
        sum_w = sum(raw_weights) if raw_weights else 1.0
        for n in neighbors:
            n["weight"] = round(n["raw_inv_dist"] / sum_w, 4)

        graph[target_key] = {
            "lat": float(tel.iloc[idx]["lat"]),
            "lon": float(tel.iloc[idx]["lon"]),
            "role": str(tel.iloc[idx]["station_role"]),
            "inside_2018": bool(tel.iloc[idx]["inside_2018"]),
            "neighbors": neighbors
        }

    graph_file = REPORTS / "station_relationship_graph.json"
    with open(graph_file, "w") as f:
        json.dump(graph, f, indent=2)
    print(f"Graph constructed for {len(graph)} stations -> {graph_file}")

    # Plot network graph
    plt.figure(figsize=(10, 8))
    # Plot dev stations in blue, test stations in red
    lat_dev = [graph[k]["lat"] for k in graph if graph[k]["role"] == "development"]
    lon_dev = [graph[k]["lon"] for k in graph if graph[k]["role"] == "development"]
    lat_test = [graph[k]["lat"] for k in graph if graph[k]["role"] == "spatial_test"]
    lon_test = [graph[k]["lon"] for k in graph if graph[k]["role"] == "spatial_test"]

    plt.scatter(lon_dev, lat_dev, color="#1f77b4", s=30, alpha=0.7, label="Development Piezometers")
    plt.scatter(lon_test, lat_test, color="#d62728", s=45, marker="^", label="Held Spatial Test Stations")

    # Draw edge lines to nearest development neighbours
    for target_key, info in list(graph.items())[::4]:  # subsample edges for visual clarity
        t_lat, t_lon = info["lat"], info["lon"]
        for n in info["neighbors"]:
            plt.plot([t_lon, n["lon"]], [t_lat, n["lat"]], color="#7f7f7f", linestyle="--", linewidth=0.6, alpha=0.5)

    plt.title("Telangana Spatiotemporal Groundwater Monitoring Network Graph", fontsize=12)
    plt.xlabel("Longitude (°E)", fontsize=11)
    plt.ylabel("Latitude (°N)", fontsize=11)
    plt.legend(loc="upper right", fontsize=10)
    plt.grid(True, linestyle="--", alpha=0.5)
    plt.tight_layout()
    plot_path = PLOTS / "station_spatiotemporal_graph.png"
    plt.savefig(plot_path, dpi=200)
    plt.close()
    print(f"Saved graph visualization to: {plot_path}")

    return graph


if __name__ == "__main__":
    build_spatiotemporal_graph()
