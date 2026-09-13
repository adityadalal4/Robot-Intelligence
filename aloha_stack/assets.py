"""Builds the MuJoCo scene files for the stacking task.

Reuses the ALOHA robot meshes/XML from gym_aloha and adds two boxes:
  - large blue box  (stays on the table, must end up BELOW)
  - small red box   (must end up resting ON TOP of the large box)
Files are written to a cache folder next to gym_aloha's assets so the
relative <include> paths keep working.
"""
import shutil
from pathlib import Path

from gym_aloha.constants import ASSETS_DIR as GYM_ALOHA_ASSETS

CACHE_DIR = Path.home() / ".cache" / "aloha_stack" / "assets"

# box geometry (half sizes, metres)
SMALL_HALF = 0.02                     # 4 cm cube, same as gym_aloha's transfer cube
LARGE_HALF = (0.035, 0.035, 0.025)    # 7 x 7 x 5 cm

BOXES = f"""
        <body name="small_box" pos="0.15 0.5 0.05">
            <joint name="small_box_joint" type="free" frictionloss="0.01" />
            <inertial pos="0 0 0" mass="0.05" diaginertia="0.002 0.002 0.002" />
            <geom condim="4" solimp="2 1 0.01" solref="0.01 1" friction="1 0.005 0.0001"
                  size="{SMALL_HALF} {SMALL_HALF} {SMALL_HALF}" type="box" name="small_box" rgba="1 0 0 1" />
        </body>
        <body name="large_box" pos="0.0 0.5 0.05">
            <joint name="large_box_joint" type="free" frictionloss="0.01" />
            <inertial pos="0 0 0" mass="0.3" diaginertia="0.004 0.004 0.004" />
            <geom condim="4" solimp="2 1 0.01" solref="0.01 1" friction="1 0.005 0.0001"
                  size="{LARGE_HALF[0]} {LARGE_HALF[1]} {LARGE_HALF[2]}" type="box" name="large_box" rgba="0.1 0.3 1 1" />
        </body>
"""

GRIPPER_ACTUATORS = """
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_left/left_finger" kp="200"  user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_left/right_finger" kp="200"  user="1"/>
"""


def _arm_actuators(side):
    return f"""
        <position ctrllimited="true" ctrlrange="-3.14158 3.14158" joint="vx300s_{side}/waist" kp="800"  user="1" forcelimited="true" forcerange="-150 150"/>
        <position ctrllimited="true" ctrlrange="-1.85005 1.25664" joint="vx300s_{side}/shoulder" kp="1600"  user="1" forcelimited="true" forcerange="-300 300"/>
        <position ctrllimited="true" ctrlrange="-1.76278 1.6057" joint="vx300s_{side}/elbow" kp="800"  user="1" forcelimited="true" forcerange="-100 100"/>
        <position ctrllimited="true" ctrlrange="-3.14158 3.14158" joint="vx300s_{side}/forearm_roll" kp="10"  user="1" forcelimited="true" forcerange="-100 100"/>
        <position ctrllimited="true" ctrlrange="-1.8675 2.23402" joint="vx300s_{side}/wrist_angle" kp="50"  user="1"/>
        <position ctrllimited="true" ctrlrange="-3.14158 3.14158" joint="vx300s_{side}/wrist_rotate" kp="20"  user="1"/>
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_{side}/left_finger" kp="200"  user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_{side}/right_finger" kp="200"  user="1"/>
"""


JOINT_XML = f"""<mujoco>
    <include file="scene.xml"/>
    <include file="vx300s_dependencies.xml"/>
    <worldbody>
        <include file="vx300s_left.xml" />
        <include file="vx300s_right.xml" />
{BOXES}
    </worldbody>
    <actuator>
{_arm_actuators("left")}
{_arm_actuators("right")}
    </actuator>
</mujoco>
"""

EE_XML = f"""<mujoco>
    <include file="scene.xml"/>
    <include file="vx300s_dependencies.xml"/>
    <equality>
        <weld body1="mocap_left" body2="vx300s_left/gripper_link" solref="0.01 1" solimp=".25 .25 0.001" />
        <weld body1="mocap_right" body2="vx300s_right/gripper_link" solref="0.01 1" solimp=".25 .25 0.001" />
    </equality>
    <worldbody>
        <include file="vx300s_left.xml" />
        <include file="vx300s_right.xml" />
        <body mocap="true" name="mocap_left" pos="0.095 0.50 0.425"/>
        <body mocap="true" name="mocap_right" pos="-0.095 0.50 0.425"/>
{BOXES}
    </worldbody>
    <actuator>
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_left/left_finger" kp="200"  user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_left/right_finger" kp="200"  user="1"/>
        <position ctrllimited="true" ctrlrange="0.021 0.057" joint="vx300s_right/left_finger" kp="200"  user="1"/>
        <position ctrllimited="true" ctrlrange="-0.057 -0.021" joint="vx300s_right/right_finger" kp="200"  user="1"/>
    </actuator>
</mujoco>
"""


def build_assets():
    """Copy gym_aloha's assets once and write the two stacking scenes. Returns (joint_xml, ee_xml) paths."""
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    for f in GYM_ALOHA_ASSETS.iterdir():
        dst = CACHE_DIR / f.name
        if not dst.exists():
            shutil.copy(f, dst)
    joint = CACHE_DIR / "bimanual_viperx_stack.xml"
    ee = CACHE_DIR / "bimanual_viperx_end_effector_stack.xml"
    joint.write_text(JOINT_XML)
    ee.write_text(EE_XML)
    return joint, ee
