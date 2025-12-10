# environment/city.py

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Tuple, List

import networkx as nx


class District(str, Enum):
    NORTH = "NORTH"
    SOUTH = "SOUTH"
    EAST = "EAST"
    WEST = "WEST"
    CENTER = "CENTER"


class RoadType(str, Enum):
    LOCAL = "LOCAL"
    ARTERIAL = "ARTERIAL"
    RING = "RING"


@dataclass
class CityConfig:
    width_km: float = 10.0
    height_km: float = 10.0
    grid_size: int = 10  # 10x10 grid
    ring_speed: float = 60.0
    arterial_speed: float = 50.0
    local_speed: float = 35.0


class City:
    """
    10x10 km city with a directed road network and time-of-day traffic.
    Nodes are (i, j) grid points mapped to coordinates.
    """

    def __init__(self, config: CityConfig | None = None):
        self.config = config or CityConfig()
        self.graph = nx.DiGraph()

        self._build_base_graph()

    # ------------- Graph construction -------------

    def _build_base_graph(self) -> None:
        n = self.config.grid_size
        dx = self.config.width_km / (n - 1)
        dy = self.config.height_km / (n - 1)

        # Add nodes
        for i in range(n):
            for j in range(n):
                x = i * dx
                y = j * dy
                district = self._district_for_coord(x, y)
                self.graph.add_node(
                    (i, j),
                    x=x,
                    y=y,
                    district=district,
                )

        # Add edges with road types
        for i in range(n):
            for j in range(n):
                if i < n - 1:
                    # horizontal edge i,j -> i+1,j and reverse
                    self._add_road((i, j), (i + 1, j))
                    self._add_road((i + 1, j), (i, j))
                if j < n - 1:
                    # vertical edge i,j -> i,j+1 and reverse
                    self._add_road((i, j), (i, j + 1))
                    self._add_road((i, j + 1), (i, j))

    def _district_for_coord(self, x: float, y: float) -> District:
        W = self.config.width_km
        H = self.config.height_km
        # Simple quadrant + center assignment
        if 3.0 < x < 7.0 and 3.0 < y < 7.0:
            return District.CENTER
        if y >= H / 2:
            return District.NORTH if x <= W / 2 else District.EAST
        else:
            return District.WEST if x <= W / 2 else District.SOUTH

    def _road_type_and_speed(self, u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[RoadType, float]:
        i1, j1 = u
        i2, j2 = v

        n = self.config.grid_size
        max_idx = n - 1

        # Ring roads at the perimeter
        if i1 in (0, max_idx) or j1 in (0, max_idx):
            return RoadType.RING, self.config.ring_speed

        # Arterial at lines 3,5,7
        if i1 in (3, 5, 7) or j1 in (3, 5, 7):
            return RoadType.ARTERIAL, self.config.arterial_speed

        # Otherwise local
        return RoadType.LOCAL, self.config.local_speed

    def _add_road(self, u: Tuple[int, int], v: Tuple[int, int]) -> None:
        (i1, j1), (i2, j2) = u, v
        dx = abs(i2 - i1) * (self.config.width_km / (self.config.grid_size - 1))
        dy = abs(j2 - j1) * (self.config.height_km / (self.config.grid_size - 1))
        distance = (dx**2 + dy**2) ** 0.5

        road_type, base_speed = self._road_type_and_speed(u, v)
        lanes = 2 if road_type == RoadType.LOCAL else (3 if road_type == RoadType.ARTERIAL else 4)

        self.graph.add_edge(
            u,
            v,
            distance=distance,
            road_type=road_type,
            base_speed=base_speed,
            current_speed=base_speed,
            lanes=lanes,
        )

    # ------------- Traffic dynamics -------------

    def update_traffic(self, hour: int, weather_factor: float = 1.0) -> None:
        """
        Update current_speed on each edge based on hour-of-day and weather.
        weather_factor < 1.0 → slower; > 1.0 → faster (rare).
        """
        # time-of-day congestion multiplier
        if 7 <= hour < 10 or 16 <= hour < 19:
            peak_factor = 0.5  # heavy congestion
        elif 6 <= hour < 7 or 10 <= hour < 12 or 15 <= hour < 16 or 19 <= hour < 21:
            peak_factor = 0.8  # mild congestion
        else:
            peak_factor = 1.0  # free flow

        for u, v, data in self.graph.edges(data=True):
            road_type: RoadType = data["road_type"]
            base_speed = data["base_speed"]

            # Ring roads less affected by traffic
            if road_type == RoadType.RING:
                congestion_factor = 0.85 * peak_factor + 0.15 * 1.0
            elif road_type == RoadType.ARTERIAL:
                congestion_factor = peak_factor
            else:  # LOCAL
                congestion_factor = 0.9 * peak_factor

            speed = base_speed * congestion_factor * weather_factor
            speed = max(5.0, speed)  # minimum speed (km/h) to avoid zero division

            data["current_speed"] = speed

    # ------------- Shortest path helpers -------------

    def shortest_path(
        self,
        origin: Tuple[int, int],
        destination: Tuple[int, int],
    ) -> List[Tuple[int, int]]:
        """
        Time-weighted shortest path.
        """
        def travel_time(u: Tuple[int, int], v: Tuple[int, int], edge_data: Dict) -> float:
            dist = edge_data["distance"]
            speed = edge_data["current_speed"]
            return dist / speed  # hours

        return nx.shortest_path(
            self.graph,
            source=origin,
            target=destination,
            weight=travel_time,
        )

    def path_distance(self, path: List[Tuple[int, int]]) -> float:
        dist = 0.0
        for u, v in zip(path[:-1], path[1:]):
            dist += self.graph[u][v]["distance"]
        return dist

    def path_travel_time(self, path: List[Tuple[int, int]]) -> float:
        time = 0.0
        for u, v in zip(path[:-1], path[1:]):
            edge = self.graph[u][v]
            time += edge["distance"] / edge["current_speed"]
        return time

    # ------------- Convenience -------------

    def random_node(self) -> Tuple[int, int]:
        return list(self.graph.nodes)[0]
