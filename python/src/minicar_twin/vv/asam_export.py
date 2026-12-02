"""Pure-stdlib ASAM OpenDRIVE 1.6 (.xodr) and OpenSCENARIO 1.2 (.xosc) exporters."""

from __future__ import annotations

from datetime import datetime, timezone
import math
from pathlib import Path
import xml.etree.ElementTree as ET

from minicar_twin.track.schema import Layout
from minicar_twin.vv.scenarios import ScenarioSpec


def _indent_xml(root: ET.Element) -> str:
    ET.indent(root, space="  ")
    return '<?xml version="1.0" encoding="utf-8"?>\n' + ET.tostring(root, encoding="unicode") + "\n"


def export_opendrive(layout: Layout, out_path: Path) -> Path:
    """Export a MiniCarTwin Layout to an ASAM OpenDRIVE 1.6 (.xodr) file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    root = ET.Element("OpenDRIVE")
    header = ET.SubElement(
        root,
        "header",
        revMajor="1",
        revMinor="6",
        name=layout.id,
        version="1.0",
        date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        north=f"{layout.mat_size[1]:.4f}",
        south="0.0000",
        east=f"{layout.mat_size[0]:.4f}",
        west="0.0000",
    )
    ET.SubElement(header, "geoReference")

    for r_idx, road_spec in enumerate(layout.roads, start=1):
        road = road_spec.road
        road_el = ET.SubElement(
            root,
            "road",
            name=road.id,
            length=f"{road.length:.6f}",
            id=str(r_idx),
            junction="-1",
        )
        ET.SubElement(road_el, "type", s="0.000000", type="town")

        plan_view = ET.SubElement(road_el, "planView")
        for seg in road.segments:
            geom = ET.SubElement(
                plan_view,
                "geometry",
                s=f"{seg.station:.6f}",
                x=f"{seg.start.x:.6f}",
                y=f"{seg.start.y:.6f}",
                hdg=f"{seg.start.heading:.6f}",
                length=f"{seg.length:.6f}",
            )
            if abs(seg.curvature) < 1e-12:
                ET.SubElement(geom, "line")
            else:
                ET.SubElement(geom, "arc", curvature=f"{seg.curvature:.8f}")

        lanes = ET.SubElement(road_el, "lanes")
        lane_sec = ET.SubElement(lanes, "laneSection", s="0.000000")
        left = ET.SubElement(lane_sec, "left")
        left_lane = ET.SubElement(left, "lane", id="1", type="driving", level="false")
        ET.SubElement(left_lane, "width", sOffset="0.0", a=f"{road.lane_width:.6f}", b="0.0", c="0.0", d="0.0")

        center = ET.SubElement(lane_sec, "center")
        ET.SubElement(center, "lane", id="0", type="none", level="false")

        right = ET.SubElement(lane_sec, "right")
        right_lane = ET.SubElement(right, "lane", id="-1", type="driving", level="false")
        ET.SubElement(right_lane, "width", sOffset="0.0", a=f"{road.lane_width:.6f}", b="0.0", c="0.0", d="0.0")
        if road.shoulder > 0.0:
            sh = ET.SubElement(right, "lane", id="-2", type="shoulder", level="false")
            ET.SubElement(sh, "width", sOffset="0.0", a=f"{road.shoulder:.6f}", b="0.0", c="0.0", d="0.0")

        objects_el = ET.SubElement(road_el, "objects")
        for cw in layout.crosswalks:
            if cw.road == road.id:
                ET.SubElement(
                    objects_el,
                    "object",
                    id=cw.id,
                    name=cw.id,
                    type="crosswalk",
                    s=f"{cw.s:.4f}",
                    t="0.0000",
                    length=f"{cw.length:.4f}",
                    width=f"{2.0 * road.lane_width:.4f}",
                )
        for sl in layout.stop_lines:
            if sl.road == road.id:
                t_off = -0.5 * road.lane_width if sl.lanes == "right" else (0.5 * road.lane_width if sl.lanes == "left" else 0.0)
                ET.SubElement(
                    objects_el,
                    "object",
                    id=sl.id,
                    name=sl.id,
                    type="stopLine",
                    s=f"{sl.s:.4f}",
                    t=f"{t_off:.4f}",
                    length=f"{sl.width:.4f}",
                    width=f"{road.lane_width:.4f}",
                )

        signals_el = ET.SubElement(road_el, "signals")
        for prop in layout.props:
            if prop.placement.road == road.id:
                ET.SubElement(
                    signals_el,
                    "signal",
                    id=prop.id,
                    name=prop.id,
                    type=prop.type,
                    s=f"{prop.placement.s:.4f}",
                    t=f"{prop.placement.lateral:.4f}",
                    hOffset=f"{math.radians(prop.placement.yaw_deg):.6f}",
                    dynamic="yes" if prop.type == "traffic_light" else "no",
                )

    out_path.write_text(_indent_xml(root), encoding="utf-8")
    return out_path


def export_openscenario(spec: ScenarioSpec, out_path: Path, opendrive_rel: str | None = None) -> Path:
    """Export a MiniCarTwin ScenarioSpec to an ASAM OpenSCENARIO 1.2 (.xosc) file."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    xodr_ref = opendrive_rel or f"{spec.track}.xodr"
    root = ET.Element("OpenSCENARIO")
    ET.SubElement(
        root,
        "FileHeader",
        revMajor="1",
        revMinor="2",
        date=datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        description=f"MiniCarTwin V&V scenario {spec.scenario_id}",
        author="MiniCarTwin",
    )
    road_net = ET.SubElement(root, "RoadNetwork")
    ET.SubElement(road_net, "LogicFile", filepath=xodr_ref)

    entities = ET.SubElement(root, "Entities")
    ego_ent = ET.SubElement(entities, "ScenarioObject", name="ego")
    ego_veh = ET.SubElement(ego_ent, "Vehicle", name="minicar_1_10", vehicleCategory="car")
    ET.SubElement(ego_veh, "Performance", maxSpeed="1.2", maxAcceleration="2.0", maxDeceleration="4.0")
    bbox = ET.SubElement(ego_veh, "BoundingBox")
    ET.SubElement(bbox, "Center", x="0.13", y="0.0", z="0.06")
    ET.SubElement(bbox, "Dimensions", width="0.19", length="0.44", height="0.12")

    for npc in spec.npcs:
        npc_id = str(npc.get("id", "npc"))
        kind = str(npc.get("kind", "lead_vehicle"))
        obj = ET.SubElement(entities, "ScenarioObject", name=npc_id)
        if kind == "pedestrian":
            ped = ET.SubElement(obj, "Pedestrian", model="mini_pedestrian", mass="0.8", name=npc_id, pedestrianCategory="pedestrian")
            pb = ET.SubElement(ped, "BoundingBox")
            ET.SubElement(pb, "Center", x="0.0", y="0.0", z="0.12")
            ET.SubElement(pb, "Dimensions", width="0.14", length="0.14", height="0.24")
        else:
            veh = ET.SubElement(obj, "Vehicle", name="npc_minicar", vehicleCategory="car")
            ET.SubElement(veh, "Performance", maxSpeed="1.0", maxAcceleration="2.0", maxDeceleration="4.0")
            vb = ET.SubElement(veh, "BoundingBox")
            ET.SubElement(vb, "Center", x="0.0", y="0.0", z="0.06")
            ET.SubElement(vb, "Dimensions", width="0.18", length="0.42", height="0.11")

    storyboard = ET.SubElement(root, "Storyboard")
    init = ET.SubElement(storyboard, "Init")
    actions = ET.SubElement(init, "Actions")

    ego_priv = ET.SubElement(actions, "Private", entityRef="ego")
    ego_tp = ET.SubElement(ET.SubElement(ego_priv, "PrivateAction"), "TeleportAction")
    ET.SubElement(ET.SubElement(ego_tp, "Position"), "RoadPosition", roadId="1", s="0.3500", t="-0.2000")

    for npc in spec.npcs:
        npc_id = str(npc.get("id", "npc"))
        s_val = float(npc.get("s", 3.0))
        t_val = float(npc.get("lateral_start", npc.get("lateral", -0.20)))
        priv = ET.SubElement(actions, "Private", entityRef=npc_id)
        tp = ET.SubElement(ET.SubElement(priv, "PrivateAction"), "TeleportAction")
        ET.SubElement(ET.SubElement(tp, "Position"), "RoadPosition", roadId="1", s=f"{s_val:.4f}", t=f"{t_val:.4f}")

    story = ET.SubElement(storyboard, "Story", name="vv_story")
    act = ET.SubElement(story, "Act", name="vv_act")
    for npc in spec.npcs:
        npc_id = str(npc.get("id", "npc"))
        kind = str(npc.get("kind", "lead_vehicle"))
        mg = ET.SubElement(act, "ManeuverGroup", maximumExecutionCount="1", name=f"mg_{npc_id}")
        ET.SubElement(ET.SubElement(mg, "Actors", selectTriggeringEntities="false"), "EntityRef", entityRef=npc_id)
        man = ET.SubElement(mg, "Maneuver", name=f"man_{npc_id}")
        ev = ET.SubElement(man, "Event", name=f"ev_{npc_id}", priority="overwrite")
        act_el = ET.SubElement(ev, "Action", name=f"act_{npc_id}")
        pa = ET.SubElement(act_el, "PrivateAction")
        if kind == "pedestrian":
            lat = ET.SubElement(pa, "LateralAction")
            lo = ET.SubElement(lat, "LaneOffsetAction", continuous="false")
            ET.SubElement(lo, "LaneOffsetActionDynamics", shape="linear", maxLateralAcc="2.0")
            ET.SubElement(ET.SubElement(lo, "LaneOffsetTarget"), "AbsoluteTargetLaneOffset", value=f"{float(npc.get('lateral_end', 0.45)):.4f}")
        elif kind == "cut_in_vehicle":
            lat = ET.SubElement(pa, "LateralAction")
            lc = ET.SubElement(lat, "LaneChangeAction")
            ET.SubElement(lc, "LaneChangeActionDynamics", dynamicsShape="sinusoidal", value=f"{float(npc.get('merge_duration', 1.2)):.4f}", dynamicsDimension="time")
            ET.SubElement(ET.SubElement(lc, "LaneChangeTarget"), "AbsoluteTargetLane", value="-1")
        else:
            lon = ET.SubElement(pa, "LongitudinalAction")
            sa = ET.SubElement(lon, "SpeedAction")
            ET.SubElement(sa, "SpeedActionDynamics", dynamicsShape="linear", value=f"{float(npc.get('brake_decel', 2.0)):.4f}", dynamicsDimension="rate")
            ET.SubElement(ET.SubElement(sa, "SpeedActionTarget"), "AbsoluteTargetSpeed", value=f"{float(npc.get('target_speed', 0.0)):.4f}")

        trig = ET.SubElement(ev, "StartTrigger")
        cond = ET.SubElement(ET.SubElement(trig, "ConditionGroup"), "Condition", name=f"trig_{npc_id}", delay="0", conditionEdge="rising")
        be = ET.SubElement(cond, "ByEntityCondition")
        ET.SubElement(ET.SubElement(be, "TriggeringEntities", triggeringEntitiesRule="any"), "EntityRef", entityRef="ego")
        ec = ET.SubElement(be, "EntityCondition")
        ET.SubElement(
            ec,
            "RelativeDistanceCondition",
            entityRef=npc_id,
            relativeDistanceType="longitudinal",
            value=f"{float(npc.get('trigger_dist', 2.2)):.4f}",
            freespace="false",
            rule="lessThan",
        )

    out_path.write_text(_indent_xml(root), encoding="utf-8")
    return out_path
