# environment/env_config.py

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List


# =========================
# Global Time Configuration
# =========================

HOURS_PER_DAY = 24
EPISODE_DAYS = 30
EPISODE_LENGTH_HOURS = HOURS_PER_DAY * EPISODE_DAYS


# =========================
# Product Configuration
# =========================

@dataclass
class ProductConfig:
    name: str
    demand_per_day: float
    unit_cost: float
    unit_price: float
    criticality: float  # 0–1
    requires_cold_chain: bool
    shelf_life_days: int


PRODUCTS: Dict[int, ProductConfig] = {
    0: ProductConfig(
        name="General painkiller",
        demand_per_day=80.0,
        unit_cost=1.0,
        unit_price=2.5,
        criticality=0.3,
        requires_cold_chain=False,
        shelf_life_days=365,
    ),
    1: ProductConfig(
        name="Antibiotic (cold chain)",
        demand_per_day=40.0,
        unit_cost=3.0,
        unit_price=7.5,
        criticality=0.8,
        requires_cold_chain=True,
        shelf_life_days=180,
    ),
    2: ProductConfig(
        name="Flu/cold medicine",
        demand_per_day=60.0,
        unit_cost=1.5,
        unit_price=4.0,
        criticality=0.4,
        requires_cold_chain=False,
        shelf_life_days=365,
    ),
    3: ProductConfig(
        name="Chronic disease medication",
        demand_per_day=30.0,
        unit_cost=5.0,
        unit_price=12.0,
        criticality=0.9,
        requires_cold_chain=False,
        shelf_life_days=365,
    ),
    4: ProductConfig(
        name="Critical ICU drug",
        demand_per_day=10.0,
        unit_cost=10.0,
        unit_price=30.0,
        criticality=1.0,
        requires_cold_chain=True,
        shelf_life_days=90,
    ),
}

NUM_PRODUCTS = len(PRODUCTS)


# =========================
# Facility Capacities & Init
# =========================

SUPPLIER_CAPACITY = 50_000
WAREHOUSE_CAPACITY = 20_000
STORE_CAPACITY = 5_000
HOSPITAL_CAPACITY = 8_000

INITIAL_INVENTORY_SUPPLIER = 20_000
INITIAL_INVENTORY_WAREHOUSE = 8_000
INITIAL_INVENTORY_STORE = 2_000
INITIAL_INVENTORY_HOSPITAL = 3_000


# =========================
# Inventory Policy Parameters
# =========================

# Simple base-stock policy: order-up-to level at each facility (heuristic)
BASE_STOCK_SUPPLIER = 40_000
BASE_STOCK_WAREHOUSE = 12_000
BASE_STOCK_STORE = 3_000
BASE_STOCK_HOSPITAL = 4_500

# Simple safety stock (units per product)
SAFETY_STOCK_WAREHOUSE = 2_000
SAFETY_STOCK_STORE = 800
SAFETY_STOCK_HOSPITAL = 1_200


# =========================
# Cost Parameters
# =========================

HOLDING_COST_PER_UNIT_HOUR = 0.001
STOCKOUT_PENALTY_PER_UNIT = 5.0
REJECTION_PENALTY_PER_UNIT = 2.0

ORDER_FIXED_COST = 50.0
ORDER_VARIABLE_COST_PER_UNIT = 0.05

DISTANCE_PENALTY_PER_KM = 0.01  # proxy for CO2


# =========================
# Fleet Configuration
# =========================

LONG_HAUL_TRUCKS_PER_SUPPLIER = 6
LOCAL_TRUCKS_PER_WAREHOUSE = 7
COLD_CHAIN_TRUCKS_PER_WAREHOUSE = 2

LONG_HAUL_TRUCK_CAPACITY = 2_000
LOCAL_TRUCK_CAPACITY = 500
COLD_CHAIN_TRUCK_CAPACITY = 300


# =========================
# Action Bounds
# =========================

MAX_ORDER_WAREHOUSE_PER_PRODUCT = 12_000  # per hour


# =========================
# Helper Functions
# =========================

def get_total_network_demand_per_day() -> float:
    return sum(p.demand_per_day for p in PRODUCTS.values())


def calculate_rop(daily_demand: float, lead_time_days: float, safety_stock: float) -> float:
    return daily_demand * lead_time_days + safety_stock


def get_days_of_supply(total_units: float, daily_demand: float) -> float:
    if daily_demand <= 0:
        return float("inf")
    return total_units / daily_demand


def validate_config() -> List[str]:
    """Basic sanity checks; returns list of warning strings (empty if OK)."""
    warnings: List[str] = []

    if NUM_PRODUCTS <= 0:
        warnings.append("No products configured!")

    for pid, p in PRODUCTS.items():
        if p.demand_per_day < 0:
            warnings.append(f"Product {pid} has negative demand_per_day.")
        if p.unit_price < p.unit_cost:
            warnings.append(f"Product {pid} has unit_price < unit_cost (negative margin).")

    if SUPPLIER_CAPACITY < INITIAL_INVENTORY_SUPPLIER:
        warnings.append("Supplier capacity < initial inventory.")

    return warnings
