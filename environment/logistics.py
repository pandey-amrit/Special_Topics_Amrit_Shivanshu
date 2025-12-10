# environment/logistics.py

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np

from .city import City
from .supply_network_v2 import SupplyNetworkV2
from . import env_config as cfg


class TruckType(str, Enum):
    LONG_HAUL = "LONG_HAUL"
    LOCAL = "LOCAL"
    COLD_CHAIN = "COLD_CHAIN"


@dataclass
class Shipment:
    id: int
    product_id: int
    quantity: float
    origin_facility_id: int
    destination_facility_id: int
    departure_time: int
    estimated_arrival: float
    actual_arrival: float | None = None
    is_delivered: bool = False
    delay_hours: float = 0.0
    path: List[Tuple[int, int]] = field(default_factory=list)


@dataclass
class Truck:
    id: int
    ttype: TruckType
    capacity: float
    home_facility_id: int
    current_node: Tuple[int, int]
    route: List[Tuple[int, int]] = field(default_factory=list)
    route_index: int = 0
    eta_to_next_node: float = 0.0
    busy: bool = False
    shipment_id: int | None = None

    total_distance_traveled: float = 0.0
    trips_completed: int = 0


class Fleet:
    def __init__(
        self,
        city: City,
        network: SupplyNetworkV2,
        rng: np.random.Generator | None = None,
    ):
        self.city = city
        self.network = network
        self.rng = rng or np.random.default_rng()

        self.trucks: Dict[int, Truck] = {}
        self.shipments: Dict[int, Shipment] = {}
        self._next_truck_id = 0
        self._next_shipment_id = 0

        self._build_fleet()

    # ------------- Initialization -------------

    def _build_fleet(self) -> None:
        # For simplicity, assume:
        # suppliers: first 2 facility ids
        suppliers = self.network.suppliers
        warehouses = self.network.warehouses

        # Long-haul trucks at suppliers
        for sid in suppliers:
            fac = self.network.facilities[sid]
            for _ in range(cfg.LONG_HAUL_TRUCKS_PER_SUPPLIER):
                self._add_truck(
                    ttype=TruckType.LONG_HAUL,
                    capacity=cfg.LONG_HAUL_TRUCK_CAPACITY,
                    home_facility_id=sid,
                    node=fac.node,
                )

        # Local + cold chain trucks at warehouses
        for wid in warehouses:
            fac = self.network.facilities[wid]
            for _ in range(cfg.LOCAL_TRUCKS_PER_WAREHOUSE):
                self._add_truck(
                    ttype=TruckType.LOCAL,
                    capacity=cfg.LOCAL_TRUCK_CAPACITY,
                    home_facility_id=wid,
                    node=fac.node,
                )
            for _ in range(cfg.COLD_CHAIN_TRUCKS_PER_WAREHOUSE):
                self._add_truck(
                    ttype=TruckType.COLD_CHAIN,
                    capacity=cfg.COLD_CHAIN_TRUCK_CAPACITY,
                    home_facility_id=wid,
                    node=fac.node,
                )

    def _add_truck(
        self,
        ttype: TruckType,
        capacity: float,
        home_facility_id: int,
        node: Tuple[int, int],
    ) -> None:
        tid = self._next_truck_id
        self._next_truck_id += 1
        self.trucks[tid] = Truck(
            id=tid,
            ttype=ttype,
            capacity=capacity,
            home_facility_id=home_facility_id,
            current_node=node,
        )

    # ------------- Shipment creation & dispatch -------------

    def create_shipment(
        self,
        product_id: int,
        quantity: float,
        origin_facility_id: int,
        destination_facility_id: int,
        current_time: int,
    ) -> Shipment:
        sid = self._next_shipment_id
        self._next_shipment_id += 1

        origin = self.network.facilities[origin_facility_id]
        dest = self.network.facilities[destination_facility_id]

        path = self.city.shortest_path(origin.node, dest.node)
        travel_time_hours = self.city.path_travel_time(path)

        shipment = Shipment(
            id=sid,
            product_id=product_id,
            quantity=quantity,
            origin_facility_id=origin_facility_id,
            destination_facility_id=destination_facility_id,
            departure_time=current_time,
            estimated_arrival=current_time + travel_time_hours,
            path=path,
        )
        self.shipments[sid] = shipment
        return shipment

    def find_available_truck(self, origin_facility_id: int, ttype: TruckType, quantity: float) -> Truck | None:
        """
        Very simple selection: any idle truck of correct type with enough capacity.
        """
        candidates: List[Truck] = []
        origin_node = self.network.facilities[origin_facility_id].node

        for truck in self.trucks.values():
            if truck.ttype != ttype or truck.busy:
                continue
            if truck.capacity < quantity:
                continue
            # preference for trucks already at origin node
            dist = 0.0 if truck.current_node == origin_node else 1.0
            candidates.append((dist, truck))

        if not candidates:
            return None

        candidates.sort(key=lambda x: x[0])
        return candidates[0][1]

    def dispatch_shipment(self, shipment: Shipment, truck: Truck) -> None:
        truck.busy = True
        truck.shipment_id = shipment.id
        truck.route = shipment.path
        truck.route_index = 0
        truck.current_node = shipment.path[0]
        truck.eta_to_next_node = 0.0  # will be advanced in update_all_trucks

    # ------------- Truck movement -------------

    def update_all_trucks(
        self,
        time_step_hours: float,
        current_time: int,
    ) -> List[Shipment]:
        """
        Move all trucks along their routes.
        Returns list of shipments delivered this step.
        """
        delivered: List[Shipment] = []

        for truck in self.trucks.values():
            if not truck.busy or truck.shipment_id is None:
                continue

            shipment = self.shipments[truck.shipment_id]

            remaining_time = time_step_hours
            while remaining_time > 0 and truck.route_index < len(truck.route) - 1:
                u = truck.route[truck.route_index]
                v = truck.route[truck.route_index + 1]
                edge = self.city.graph[u][v]
                edge_travel_time = edge["distance"] / edge["current_speed"]

                if truck.eta_to_next_node <= 0.0:
                    truck.eta_to_next_node = edge_travel_time

                if remaining_time >= truck.eta_to_next_node:
                    # reach next node
                    remaining_time -= truck.eta_to_next_node
                    truck.total_distance_traveled += edge["distance"]
                    truck.current_node = v
                    truck.route_index += 1
                    truck.eta_to_next_node = 0.0
                else:
                    truck.eta_to_next_node -= remaining_time
                    remaining_time = 0.0

            # Check delivery
            if truck.route_index >= len(truck.route) - 1:
                # Arrived at destination
                shipment.is_delivered = True
                shipment.actual_arrival = current_time + time_step_hours - remaining_time
                shipment.delay_hours = max(0.0, (shipment.actual_arrival - shipment.estimated_arrival))
                delivered.append(shipment)

                truck.busy = False
                truck.shipment_id = None
                truck.trips_completed += 1
                truck.route = []
                truck.route_index = 0
                truck.eta_to_next_node = 0.0

        return delivered

    # ------------- Metrics -------------

    def total_distance(self) -> float:
        return sum(t.total_distance_traveled for t in self.trucks.values())

    def active_shipments(self) -> int:
        return sum(1 for s in self.shipments.values() if not s.is_delivered)
