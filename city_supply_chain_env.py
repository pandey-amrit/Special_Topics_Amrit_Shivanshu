# city_supply_chain_env.py
"""
Gymnasium-based RL environment for pharmaceutical supply chain optimization.
"""

from __future__ import annotations

import numpy as np
import gymnasium as gym
from gymnasium import spaces
from typing import Any, Dict, Tuple

from environment.city import City
from environment.supply_network_v2 import SupplyNetworkV2, FacilityType
from environment import env_config as cfg


class CitySupplyChainEnv(gym.Env):
    """
    Reinforcement Learning Environment for City Pharmaceutical Supply Chain.
    
    Agent controls shipment decisions from warehouses to stores/hospitals.
    Goal: Maximize service level while minimizing costs.
    """
    
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 4}
    
    def __init__(
        self,
        seed: int | None = None,
        max_steps: int = 720,  # 30 days * 24 hours
        render_mode: str | None = None,
    ):
        super().__init__()
        
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.current_step = 0
        
        # Initialize RNG
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        else:
            self._np_random = np.random.default_rng()
        
        # Build city and supply network
        self.city = City()
        self.network = SupplyNetworkV2(self.city, rng=self._np_random)
        
        # Environment dimensions
        self.num_warehouses = len(self.network.warehouses)
        self.num_stores = len(self.network.stores)
        self.num_products = len(cfg.PRODUCTS)
        
        # Define action and observation spaces
        self._setup_spaces()
        
        # Metrics tracking
        self.episode_metrics = {
            "total_reward": 0.0,
            "demand_served": 0.0,
            "unmet_demand": 0.0,
            "total_shipments": 0.0,
            "service_level": 0.0,
        }
    
    def _setup_spaces(self):
        """Define action and observation spaces."""
        # Action: shipment quantity from each warehouse to each store for each product
        # Shape: (num_warehouses, num_stores, num_products)
        action_dim = self.num_warehouses * self.num_stores * self.num_products
        self.action_space = spaces.Box(
            low=0.0,
            high=1.0,  # Normalized [0, 1], will scale later
            shape=(action_dim,),
            dtype=np.float32,
        )
        
        # Observation: inventory levels, demands, time features
        # Per facility: on_hand for each product
        # Per store: recent demand for each product
        # Global: time features (day, hour)
        
        inventory_dim = len(self.network.facilities) * self.num_products
        demand_dim = self.num_stores * self.num_products
        time_dim = 4  # day_of_month, hour, sin(hour), cos(hour)
        
        self.obs_dim = inventory_dim + demand_dim + time_dim
        
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(self.obs_dim,),
            dtype=np.float32,
        )
    
    def reset(
        self,
        seed: int | None = None,
        options: Dict[str, Any] | None = None,
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Reset environment to initial state."""
        super().reset(seed=seed)
        
        if seed is not None:
            self._np_random = np.random.default_rng(seed)
        
        # Rebuild network
        self.city = City()
        self.network = SupplyNetworkV2(self.city, rng=self._np_random)
        
        self.current_step = 0
        self.current_day = 0
        self.current_hour = 0
        self.temperature = 10.0
        
        # Reset metrics
        self.episode_metrics = {
            "total_reward": 0.0,
            "demand_served": 0.0,
            "unmet_demand": 0.0,
            "total_shipments": 0.0,
            "service_level": 0.0,
        }
        
        obs = self._get_observation()
        info = self._get_info()
        
        return obs, info
    
    def step(self, action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        """Execute one step in the environment."""
        # 1. Parse action (shipment decisions)
        shipments = self._parse_action(action)
        
        # 2. Execute shipments (from warehouses to stores)
        shipment_cost = self._execute_shipments(shipments)
        
        # 3. Generate demands at stores
        demands = self.network.generate_store_demands(
            current_day=self.current_day,
            hour_of_day=self.current_hour,
            temperature_c=self.temperature,
        )
        
        # 4. Fulfill demands from store inventory
        demand_served, unmet_demand = self.network.apply_store_demands(demands)
        
        # 5. Stores reorder from warehouses (base-stock policy)
        reorders = self.network.compute_store_reorder_quantities()
        
        # 6. Calculate reward
        reward = self._calculate_reward(
            demand_served=demand_served,
            unmet_demand=unmet_demand,
            shipment_cost=shipment_cost,
        )
        
        # 7. Update metrics
        self.episode_metrics["total_reward"] += reward
        self.episode_metrics["demand_served"] += demand_served
        self.episode_metrics["unmet_demand"] += unmet_demand
        self.episode_metrics["total_shipments"] += shipment_cost
        
        # 8. Advance time
        self.current_step += 1
        self.current_hour = (self.current_hour + 1) % 24
        if self.current_hour == 0:
            self.current_day += 1
            self.temperature = self._np_random.normal(10.0, 5.0)
        
        # 9. Check termination
        terminated = self.current_step >= self.max_steps
        truncated = False
        
        # 10. Get observation and info
        obs = self._get_observation()
        info = self._get_info()
        info["demand_served"] = demand_served
        info["unmet_demand"] = unmet_demand
        info["shipment_cost"] = shipment_cost
        
        return obs, reward, terminated, truncated, info
    
    def _parse_action(self, action: np.ndarray) -> Dict[Tuple[int, int, int], float]:
        """
        Parse flat action array into shipment decisions.
        Returns: dict[(warehouse_id, store_id, product_id)] = quantity
        """
        shipments = {}
        idx = 0
        for wh_id in self.network.warehouses:
            for store_id in self.network.stores:
                for prod_id in cfg.PRODUCTS.keys():
                    # Scale action from [0, 1] to actual units
                    max_shipment = 100.0  # Max units per shipment
                    qty = action[idx] * max_shipment
                    shipments[(wh_id, store_id, prod_id)] = qty
                    idx += 1
        return shipments
    
    def _execute_shipments(self, shipments: Dict[Tuple[int, int, int], float]) -> float:
        """
        Execute shipments from warehouses to stores.
        Returns: total shipment cost.
        """
        total_cost = 0.0
        
        for (wh_id, store_id, prod_id), qty in shipments.items():
            if qty <= 0:
                continue
            
            wh_fac = self.network.facilities[wh_id]
            store_fac = self.network.facilities[store_id]
            
            # Check warehouse inventory
            wh_inv = wh_fac.ensure_product(prod_id)
            actual_qty = min(qty, wh_inv.on_hand)
            
            if actual_qty > 0:
                # Deduct from warehouse
                wh_inv.on_hand -= actual_qty
                
                # Add to store (with capacity constraint)
                accepted, rejected = store_fac.receive_shipment(prod_id, actual_qty)
                
                # Calculate shipping cost (distance-based)
                path = self.city.shortest_path(wh_fac.node, store_fac.node)
                distance = self.city.path_distance(path) if path else 1.0
                cost_per_unit_km = 0.1
                total_cost += actual_qty * distance * cost_per_unit_km
        
        return total_cost
    
    def _calculate_reward(
        self,
        demand_served: float,
        unmet_demand: float,
        shipment_cost: float,
    ) -> float:
        """Calculate reward based on service level and costs."""
        # Positive reward for serving demand
        service_reward = demand_served * 1.0
        
        # Penalty for unmet demand (severe)
        unmet_penalty = unmet_demand * 5.0
        
        # Penalty for shipping costs
        cost_penalty = shipment_cost * 0.1
        
        reward = service_reward - unmet_penalty - cost_penalty
        
        return reward
    
    def _get_observation(self) -> np.ndarray:
        """Construct observation vector."""
        obs_parts = []
        
        # 1. Inventory levels at all facilities (normalized by capacity)
        for fac_id in sorted(self.network.facilities.keys()):
            fac = self.network.facilities[fac_id]
            for prod_id in cfg.PRODUCTS.keys():
                inv = fac.ensure_product(prod_id)
                # Normalize by facility capacity to keep values in reasonable range
                normalized_inv = inv.on_hand / max(fac.capacity, 1.0)
                obs_parts.append(np.clip(normalized_inv, 0.0, 2.0))  # Clip to [0, 2]
        
        # 2. Recent demand at stores (use zeros for simplicity, or track history)
        for _ in self.network.stores:
            for _ in cfg.PRODUCTS.keys():
                obs_parts.append(0.0)  # Placeholder for demand history
        
        # 3. Time features
        obs_parts.append(float(self.current_day) / 30.0)  # Normalize day
        obs_parts.append(float(self.current_hour) / 24.0)  # Normalize hour
        obs_parts.append(np.sin(2 * np.pi * self.current_hour / 24))
        obs_parts.append(np.cos(2 * np.pi * self.current_hour / 24))
        
        obs = np.array(obs_parts, dtype=np.float32)
        
        # Final check for NaN/Inf
        obs = np.nan_to_num(obs, nan=0.0, posinf=1.0, neginf=0.0)
        
        return obs
    
    def _get_info(self) -> Dict[str, Any]:
        """Get additional info dict."""
        total_demand = self.episode_metrics["demand_served"] + self.episode_metrics["unmet_demand"]
        if total_demand > 0:
            service_level = self.episode_metrics["demand_served"] / total_demand
        else:
            service_level = 1.0
        
        self.episode_metrics["service_level"] = service_level
        
        return {
            "step": self.current_step,
            "day": self.current_day,
            "hour": self.current_hour,
            "service_level": service_level,
        }
    
    def render(self):
        """Render the environment (optional)."""
        if self.render_mode == "human":
            print(f"Step: {self.current_step}, Day: {self.current_day}, Hour: {self.current_hour}")
            print(f"Service Level: {self.episode_metrics['service_level']:.2%}")
    
    def close(self):
        """Clean up resources."""
        pass
