# DASL dual RB5 replay at 1 m

Unzip from the existing dasl-dual-arm-sim project root using unzip -n. Run the following command on Ubuntu.

    uv run python scripts/24b_simultaneous.py

Both recordings start at frame zero. Episode 65 holds its final position after 57.13 s while episode 66 continues to 65.50 s. The MP4 shows this replay at 4× speed. The script uses the existing rb5_model.py and adjacent rb5-lunchbox-packing/configs/sim.yaml. Run with --check for only the clearance report.

Both bases face the same direction. Mount centers are at X = -0.5 and +0.5 m. The 30 Hz scan covers 36 moving link pairs and 12 opposite-base pairs. The closest pair was left_link6 and right_link3 at 47.20 s, with 172.945 mm separation. Minimum opposite-base clearance was 556.388 mm. A separate 300 Hz check with linear joint interpolation gave the same minima over 19,641 samples.

Simulation only. The 50 mm threshold is an experimental setting. Checks exclude grippers, carried objects, self collisions and the surrounding workspace. Episode 65 retains 219 wrist3 samples outside the MJCF range. No hardware commands or physical mounting approval.

Data adapted from Taeuk Sun, RB5 Lunchbox Packing Demonstrations, https://huggingface.co/datasets/sunuk000/rb5-lunchbox-packing under https://creativecommons.org/licenses/by/4.0/ . Episodes 65 and 66 were extracted with Script 23 without cameras, combined and rendered on the RB5-850E model. Original RB5-850 encoder samples are preserved.
