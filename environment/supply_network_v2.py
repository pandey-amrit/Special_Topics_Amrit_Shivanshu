# environment/supply_network_v2.py

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Dict, List, Tuple

import numpy as np

from .city import City, District
from . import env_config as cfg


@dataclass
class InventoryState:
    on_hand: float = 0.0
    on_order: float = 0.0
    backorder: float = 0.0


class FacilityType(str, Enum):
    SUPPLIER = "SUPPLIER"
    WAREHOUSE = "WAREHOUSE"
    STORE = "STORE"
    HOSPITAL = "HOSPITAL"


@dataclass
class Facility:
    id: int
    name: str
    ftype: FacilityType
    node: Tuple[int, int]
    district: District
    capacity: float
    is_hospital: bool = False
    inventory: Dict[int, InventoryState] = field(default_factory=dict)
    total_rejected: float = 0.0

    def ensure_product(self, pid: int) -> InventoryState:
        if pid not in self.inventory:
            self.inventory[pid] = InventoryState()
        return self.inventory[pid]

    def total_on_hand(self) -> float:
        return sum(s.on_hand for s in self.inventory.values())

    def receive_shipment(self, product_id: int, quantity: float) -> Tuple[float, float]:
        """
        Returns (accepted_qty, rejected_qty).
        """
        inv = self.ensure_product(product_id)

        available_capacity = max(self.capacity - self.total_on_hand(), 0.0)
        accepted = min(quantity, available_capacity)
        rejected = quantity - accepted

        inv.on_hand += accepted
        self.total_rejected += rejected

        return accepted, rejected


class SupplyNetworkV2:
    """
    Builds pharma supply network on top of a City.
    """

    def __init__(self, city: City, rng: np.random.Generator | None = None):
        self.city = city
        self.rng = rng or np.random.default_rng()

        self.facilities: Dict[int, Facility] = {}
        self.suppliers: List[int] = []
        self.warehouses: List[int] = []
        self.stores: List[int] = []

        self._build_facilities()
        self._init_inventories()

    # ------------- Facility construction -------------

    def _pick_node_in_district(self, district: District) -> Tuple[int, int]:
        nodes = [n for n, data in self.city.graph.nodes(data=True) if data["district"] == district]
        if not nodes:  # fallback
            nodes = list(self.city.graph.nodes)
        return nodes[self.rng.integers(0, len(nodes))]

    def _build_facilities(self) -> None:
        fid = 0

        # Suppliers (2): West, East
        for district, name in [(District.WEST, "PharmaCo West"), (District.EAST, "PharmaCo East")]:
            node = self._pick_node_in_district(district)
            fac = Facility(
                id=fid,
                name=name,
                ftype=FacilityType.SUPPLIER,
                node=node,
                district=district,
                capacity=cfg.SUPPLIER_CAPACITY,
            )
            self.facilities[fid] = fac
            self.suppliers.append(fid)
            fid += 1

        # Warehouses (4): North, South, East, West
        wh_districts = [
            (District.NORTH, "WH North"),
            (District.SOUTH, "WH South"),
            (District.EAST, "WH East"),
            (District.WEST, "WH West"),
        ]
        for district, name in wh_districts:
            node = self._pick_node_in_district(district)
            fac = Facility(
                id=fid,
                name=name,
                ftype=FacilityType.WAREHOUSE,
                node=node,
                district=district,
                capacity=cfg.WAREHOUSE_CAPACITY,
            )
            self.facilities[fid] = fac
            self.warehouses.append(fid)
            fid += 1

        # Stores/Hospitals: random spread
        num_stores = 12
        hospital_indices = self.rng.choice(num_stores, size=4, replace=False)

        all_nodes = list(self.city.graph.nodes)
        for i in range(num_stores):
            node = all_nodes[self.rng.integers(0, len(all_nodes))]
            district = self.city.graph.nodes[node]["district"]
            is_hospital = i in hospital_indices
            name = f"{'Hospital' if is_hospital else 'Store'} {i}"

            capacity = cfg.HOSPITAL_CAPACITY if is_hospital else cfg.STORE_CAPACITY

            fac = Facility(
                id=fid,
                name=name,
                ftype=FacilityType.HOSPITAL if is_hospital else FacilityType.STORE,
                node=node,
                district=district,
                capacity=capacity,
                is_hospital=is_hospital,
            )
            self.facilities[fid] = fac
            self.stores.append(fid)
            fid += 1

    def _init_inventories(self) -> None:
        for fac in self.facilities.values():
            if fac.ftype == FacilityType.SUPPLIER:
                base = cfg.INITIAL_INVENTORY_SUPPLIER
            elif fac.ftype == FacilityType.WAREHOUSE:
                base = cfg.INITIAL_INVENTORY_WAREHOUSE
            elif fac.ftype == FacilityType.HOSPITAL:
                base = cfg.INITIAL_INVENTORY_HOSPITAL
            else:
                base = cfg.INITIAL_INVENTORY_STORE

            for pid in cfg.PRODUCTS.keys():
                inv = fac.ensure_product(pid)
                inv.on_hand = base

    # ------------- Demand generation -------------

    def _seasonality_multiplier(self, day: int, product_id: int) -> float:
        # crude "flu season" model for flu/cold medicine & painkillers
        if product_id in (0, 2):  # painkiller, flu/cold
            if day < 60 or day > 300:
                return 1.4
        return 1.0

    def _weather_multiplier(self, temperature_c: float, product_id: int) -> float:
        if product_id in (0, 2) and temperature_c < 0:
            return 1.2
        return 1.0

    def _outbreak_multiplier(self, product_id: int) -> float:
        # occasional demand spikes for antibiotics / ICU drug
        if product_id in (1, 4) and self.rng.random() < 0.02:
            return self.rng.uniform(1.5, 3.0)
        return 1.0

    def generate_store_demands(
        self,
        current_day: int,
        hour_of_day: int,
        temperature_c: float = 10.0,
    ) -> Dict[int, Dict[int, float]]:
        """
        Returns: dict[facility_id][product_id] = demand in units this hour.
        """
        demands: Dict[int, Dict[int, float]] = {}

        for fid in self.stores:
            fac = self.facilities[fid]
            demands[fid] = {}
            for pid, p_cfg in cfg.PRODUCTS.items():
                base_daily = p_cfg.demand_per_day

                # Hospitals have higher multipliers
                facility_mult = 1.5 if fac.is_hospital else 1.0

                # Convert to hourly
                mean_hourly = base_daily / 24.0

                # Apply seasonality, weather, outbreak
                m_season = self._seasonality_multiplier(current_day, pid)
                m_weather = self._weather_multiplier(temperature_c, pid)
                m_outbreak = self._outbreak_multiplier(pid)

                lam = mean_hourly * facility_mult * m_season * m_weather * m_outbreak
                lam = max(lam, 0.01)

                # Poisson demand
                q = self.rng.poisson(lam)
                demands[fid][pid] = float(q)

        return demands

    # ------------- Demand fulfillment & store policy -------------

    def apply_store_demands(
        self,
        demands: Dict[int, Dict[int, float]],
    ) -> Tuple[float, float]:
        """
        Fulfill demand from store/hospital inventory.
        Returns (demand_served, unmet_demand).
        """
        served = 0.0
        unmet = 0.0

        for fid, prod_dem in demands.items():
            fac = self.facilities[fid]
            for pid, q in prod_dem.items():
                inv = fac.ensure_product(pid)
                if inv.on_hand >= q:
                    inv.on_hand -= q
                    served += q
                else:
                    served += inv.on_hand
                    unmet += (q - inv.on_hand)
                    inv.on_hand = 0.0
                    inv.backorder += (q - inv.on_hand)

        return served, unmet

    def compute_store_reorder_quantities(self) -> Dict[int, Dict[int, float]]:
        """
        Simple base-stock reorder policy at stores/hospitals (not yet converted to shipments).
        Returns: dict[facility_id][product_id] = desired reorder qty.
        """
        reorders: Dict[int, Dict[int, float]] = {}
        for fid in self.stores:
            fac = self.facilities[fid]
            reorders[fid] = {}
            for pid in cfg.PRODUCTS.keys():
                inv = fac.ensure_product(pid)
                base_stock = cfg.BASE_STOCK_HOSPITAL if fac.is_hospital else cfg.BASE_STOCK_STORE
                gap = base_stock - inv.on_hand
                reorders[fid][pid] = max(gap, 0.0)
        return reorders
