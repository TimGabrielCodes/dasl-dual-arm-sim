"""Run the actual integrated control-loop regression via unittest discovery."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "examples"))
from direct_rb5_teleop import Regression
