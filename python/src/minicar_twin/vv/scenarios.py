"""Parameterized V&V scenario matrix covering static rules, dynamic traffic, sensor noise, and control latency."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from typing import Any


@dataclass(frozen=True)
class ScenarioSpec:
    scenario_id: str
    track: str
    style: str
    category: str
    seed: int
    target_distance_m: float
    max_steps: int
    fog_density: float = 0.0
    camera_noise_std: float = 0.0
    lidar_noise_std: float = 0.0
    lidar_dropout: float = 0.0
    control_latency_ms: int = 0
    start_s: float = 0.35
    sun_pitch_deg: float = -50.0
    exposure_ev: float = 12.5
    deterministic_render: bool = True
    npcs: list[dict[str, Any]] = field(default_factory=list)
    notes: str = ""

    def to_ue_scenario_json(self) -> str:
        payload: dict[str, Any] = {
            "target_distance_m": self.target_distance_m,
            "deterministic_render": self.deterministic_render,
            "lidar_noise_std_m": self.lidar_noise_std,
            "lidar_dropout_prob": self.lidar_dropout,
            "npcs": self.npcs,
        }
        return json.dumps(payload)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_vv_scenarios() -> list[ScenarioSpec]:
    """Build 24 deterministic closed-loop V&V scenarios across ring and chicane tracks."""
    specs: list[ScenarioSpec] = []
    idx = 0

    for track in ("ring", "chicane"):
        style = "holdout" if track == "chicane" else "default"

        # 1. Static rule baselines (2 lighting/signal variants per track = 4)
        for seed, sun_p, exp_ev in ((101, -50.0, 12.5), (202, -42.0, 12.2)):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_static_rules_s{seed}",
                    track=track,
                    style=style,
                    category="static_rules",
                    seed=seed,
                    target_distance_m=10.5,
                    max_steps=420,
                    start_s=0.0 if track == "chicane" else 0.35,
                    sun_pitch_deg=sun_p,
                    exposure_ev=exp_ev,
                    notes="Baseline lane following + stop sign + traffic light compliance",
                )
            )

        # 2. Lead vehicle sudden braking (slowdown follow + full-stop AEB per track = 4)
        for headway_s, init_spd, tgt_spd, tgt_dist, brake in (
            (2.8, 0.50, 0.20, 5.2, 2.2),
            (3.4, 0.45, 0.00, 1.9, 2.8),
        ):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_lead_brake_s{int(headway_s * 10)}",
                    track=track,
                    style=style,
                    category="lead_brake",
                    seed=300 + idx,
                    target_distance_m=tgt_dist,
                    max_steps=380,
                    npcs=[
                        {
                            "id": "lead_car",
                            "kind": "lead_vehicle",
                            "s": headway_s,
                            "lateral": -0.20,
                            "speed": init_spd,
                            "target_speed": tgt_spd,
                            "trigger_dist": 2.2,
                            "brake_decel": brake,
                        }
                    ],
                    notes="Lead vehicle brakes suddenly when ego closes within trigger_dist",
                )
            )

        # 3. Pedestrian unexpected crossing (2 locations/speeds per track = 4)
        for ped_s, cross_spd in ((3.2, 0.50), (5.2, 0.65)):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_ped_cross_s{int(ped_s * 10)}",
                    track=track,
                    style=style,
                    category="pedestrian_cross",
                    seed=400 + idx,
                    target_distance_m=8.0,
                    max_steps=360,
                    npcs=[
                        {
                            "id": "ped_cross",
                            "kind": "pedestrian",
                            "s": ped_s,
                            "lateral_start": -0.58,
                            "lateral_end": 0.45,
                            "cross_speed": cross_spd,
                            "trigger_dist": 2.5,
                        }
                    ],
                    notes="Pedestrian steps off curb into ego lane when ego approaches",
                )
            )

        # 4. Aggressive cut-in vehicle (2 merge durations per track = 4)
        for cut_s, merge_dur in ((3.4, 1.3), (4.6, 1.0)):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_cut_in_s{int(cut_s * 10)}",
                    track=track,
                    style=style,
                    category="cut_in",
                    seed=500 + idx,
                    target_distance_m=5.2,
                    max_steps=380,
                    npcs=[
                        {
                            "id": "cutin_car",
                            "kind": "cut_in_vehicle",
                            "s": cut_s,
                            "lateral_start": 0.20,
                            "lateral_end": -0.20,
                            "speed": 0.35,
                            "target_speed": 0.20,
                            "merge_duration": merge_dur,
                            "trigger_dist": 2.3,
                            "brake_decel": 1.8,
                        }
                    ],
                    notes="Adjacent vehicle cuts into ego lane and slows down",
                )
            )

        # 5. Noisy / dropout LiDAR stress (2 levels per track = 4)
        for lidar_noise, dropout in ((0.03, 0.08), (0.06, 0.15)):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_noisy_lidar_n{int(lidar_noise * 100)}",
                    track=track,
                    style=style,
                    category="noisy_lidar",
                    seed=600 + idx,
                    target_distance_m=5.0,
                    max_steps=380,
                    lidar_noise_std=lidar_noise,
                    lidar_dropout=dropout,
                    npcs=[
                        {
                            "id": "lead_noisy",
                            "kind": "lead_vehicle",
                            "s": 3.4,
                            "lateral": -0.20,
                            "speed": 0.42,
                            "target_speed": 0.20,
                            "trigger_dist": 2.1,
                            "brake_decel": 2.4,
                        }
                    ],
                    notes="Gaussian range noise + beam dropout during dynamic braking",
                )
            )

        # 6. Camera fog + sensor noise degradation (2 levels per track = 4)
        for fog, cam_noise in ((0.22, 6.0), (0.38, 12.0)):
            idx += 1
            specs.append(
                ScenarioSpec(
                    scenario_id=f"vv_{idx:02d}_{track}_fog_f{int(fog * 100)}",
                    track=track,
                    style=style,
                    category="fog_degradation",
                    seed=700 + idx,
                    target_distance_m=9.0,
                    max_steps=380,
                    fog_density=fog,
                    camera_noise_std=cam_noise,
                    notes="Synthetic atmospheric fog + RGB Gaussian sensor noise stress",
                )
            )

    assert len(specs) == 24, f"Expected 24 scenarios, got {len(specs)}"
    return specs
