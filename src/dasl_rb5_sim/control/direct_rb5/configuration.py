"""Strict DASL configuration; no hardware imports."""
from functools import lru_cache
from pathlib import Path
from math import isfinite
import yaml

def repo_root():
    return Path(__file__).resolve().parents[4]

class StrictLoader(yaml.SafeLoader):
    def construct_mapping(self, node, deep=False):
        out = {}
        for key_node, value_node in node.value:
            key = self.construct_object(key_node, deep=deep)
            if not isinstance(key, str) or key in out:
                raise ValueError(f"invalid or duplicate YAML key: {key!r}")
            out[key] = self.construct_object(value_node, deep=deep)
        return out

def keys(value, expected, label):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ValueError(f"invalid {label} keys")

def positive(value, label):
    if type(value) not in (int, float) or not isfinite(value) or value <= 0:
        raise ValueError(f"invalid {label}")
    return float(value)

def load_real_config(root=None):
    path = (repo_root() if root is None else Path(root)) / "configs/real.yaml"
    with path.open() as handle:
        data = yaml.load(handle, Loader=StrictLoader)
    keys(data, ("upstream","profiles","timing","workspace","leader","followers","geometry","diagnostics"), "real.yaml")
    # Keep the known physical baseline fixed until separately commissioned.
    locked = {'upstream': {'real': 'external/rb5-lunchbox-packing/configs/real.yaml', 'robot': 'external/rb5-lunchbox-packing/configs/robot.yaml'}, 'timing': {'period_s': 0.02, 'max_telemetry_age_s': 0.05, 'upstream_max_gap_s': 0.03, 'max_late_cycles': 3, 'dual_send_gap_max_ms': 60, 'paired_send_gap_ms': 50}, 'workspace': {'default': 'rectangular', 'commissioning_radius_mm': 25.0, 'joint_travel_max_deg': 20.0, 'expanded_joint_travel_max_deg': 60.0, 'rectangular_half_mm': [150.0, 150.0, 50.0], 'expanded_lower_mm': [-1650.0, -1300.0, -50.0], 'expanded_upper_mm': [1650.0, 150.0, 2550.0]}, 'followers': {'left': '10.0.2.6', 'right': '10.0.2.7'}, 'geometry': {'mounts': 'configs/direct_rb5_mounts.json'}}
    for key, expected in locked.items():
        if data[key] != expected:
            raise ValueError(f"{key} differs from the published baseline")
    keys(data["leader"], ("port","filter_source"), "leader")
    if data["leader"]["filter_source"] != "upstream" or not isinstance(data["leader"]["port"],str) or not data["leader"]["port"].strip():
        raise ValueError("invalid leader settings")
    keys(data["diagnostics"], ("frequency_hz",), "diagnostics")
    if positive(data["diagnostics"]["frequency_hz"], "diagnostics frequency") > 5:
        raise ValueError("diagnostics frequency exceeds 5 Hz")
    keys(data["profiles"], ("commissioning","taeuk"), "profiles")
    commissioning = data["profiles"]["commissioning"]
    taeuk = data["profiles"]["taeuk"]
    keys(commissioning, {'speed_mm_s': 20.0, 'accel_mm_s2': 100.0, 'joint_speed_deg_s': 20.0, 'travel_mm': 25.0, 'joint_travel_deg': 20.0, 'lead_mm': 2.0}, "commissioning profile")
    for field, cap in {'speed_mm_s': 20.0, 'accel_mm_s2': 100.0, 'joint_speed_deg_s': 20.0, 'travel_mm': 25.0, 'joint_travel_deg': 20.0, 'lead_mm': 2.0}.items():
        if positive(commissioning[field], field) > cap:
            raise ValueError(f"commissioning {field} exceeds baseline")
    keys(taeuk, ("speed_mm_s","tangential_speed_mm_s","accel_mm_s2","joint_caps_deg_s","lead_mm"), "Taeuk profile")
    for field in ("speed_mm_s","tangential_speed_mm_s","accel_mm_s2","lead_mm"):
        positive(taeuk[field], field)
    if not isinstance(taeuk["joint_caps_deg_s"],list) or len(taeuk["joint_caps_deg_s"]) != 6:
        raise ValueError("Taeuk profile requires six joint caps")
    for cap in taeuk["joint_caps_deg_s"]:
        positive(cap, "joint cap")
    return data

@lru_cache(maxsize=1)
def real_config():
    return load_real_config()
