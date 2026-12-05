from pathlib import Path
import numpy as np
import roboticstoolbox as rtb
import trimesh
from spatialmath import SE3

from manipulator_arm.kinematics import forward_kinematics, inverse_kinematics_position
from manipulator_arm.simulation import (
    GRIPPER_CLOSED_MESH,
    GRIPPER_OPEN_MESH,
    MESH_FILENAMES,
    MESHES_DIR,
    URDF_PATH,
    VALVE_MESH,
    VALVE_TOOL_OFFSET,
    base_floor_offset,
    load_robot,
)
from .render import Camera, Scene, render
from .workspace_trajectory import append_cartesian_segment

# Waypoints for the 5-phase valve-opening trajectory
Q_HOME = np.array([0.0, np.deg2rad(-10.0), 0.08, 0.0])
Q_APPROACH = np.array([np.deg2rad(40.0), np.deg2rad(-38.0), 0.08, 0.0])
Q_ENGAGE = np.array([np.deg2rad(40.0), np.deg2rad(-38.0), 0.24, 0.0])
Q_TURN = np.array([np.deg2rad(40.0), np.deg2rad(-38.0), 0.24, np.pi / 2.0])
Q_RETRACT = np.array([np.deg2rad(40.0), np.deg2rad(-38.0), 0.08, np.pi / 2.0])

LINK_COLORS = (
    (0.26, 0.30, 0.35, 1.0),
    (0.82, 0.85, 0.89, 1.0),
    (0.16, 0.45, 0.74, 1.0),
    (0.88, 0.90, 0.93, 1.0),
    (0.26, 0.30, 0.35, 1.0),
    (0.90, 0.62, 0.12, 1.0),
)
VALVE_COLOR = (0.88, 0.30, 0.12, 1.0)
STAND_COLOR = (0.46, 0.51, 0.56, 1.0)
TRAIL_RGB = (0xE0 / 255.0, 0x31 / 255.0, 0x31 / 255.0)
GRID_VALUES = (-0.50, -0.25, 0.0, 0.25, 0.50, 0.75, 1.00)
TRAIL_SECONDS = 1.0  # length of the fading tool-centre-point trail


def generate_valve_trajectory(dt_s: float = 0.05, segment_steps: int = 25, dwell_steps: int = 5):
    p_home = forward_kinematics(Q_HOME)[:3, 3]
    p_approach = forward_kinematics(Q_APPROACH)[:3, 3]
    p_engage = forward_kinematics(Q_ENGAGE)[:3, 3]
    p_retract = forward_kinematics(Q_RETRACT)[:3, 3]

    s_profile = np.asarray(rtb.quintic(0.0, 1.0, segment_steps).q, dtype=float)
    waypoints = []
    gripper_states = []

    # 1. Home -> Approach
    append_cartesian_segment(waypoints, p_home, p_approach, 0.0, s_profile, skip_first=False)
    gripper_states.extend([False] * len(waypoints))

    # 2. Approach -> Engage
    before = len(waypoints)
    append_cartesian_segment(waypoints, p_approach, p_engage, 0.0, s_profile, skip_first=True)
    gripper_states.extend([False] * (len(waypoints) - before))

    # 3. Close gripper
    for _ in range(dwell_steps):
        waypoints.append(Q_ENGAGE.copy())
        gripper_states.append(True)

    # 4. Turn valve 90 deg
    t4_start, t4_end = float(Q_ENGAGE[3]), float(Q_TURN[3])
    for s_val in s_profile[1:]:
        t4 = t4_start + float(s_val) * (t4_end - t4_start)
        waypoints.append(inverse_kinematics_position(p_engage, theta4=t4))
        gripper_states.append(True)

    # 5. Open gripper and retract
    for _ in range(dwell_steps):
        waypoints.append(Q_TURN.copy())
        gripper_states.append(False)

    before = len(waypoints)
    append_cartesian_segment(waypoints, p_engage, p_retract, t4_end, s_profile, skip_first=True)
    gripper_states.extend([False] * (len(waypoints) - before))

    q_arr = np.vstack(waypoints)
    xyz_arr = np.vstack([forward_kinematics(q)[:3, 3] for q in q_arr])
    t_s = np.arange(len(q_arr)) * dt_s
    dq = np.gradient(q_arr, dt_s, axis=0)
    ddq = np.gradient(dq, dt_s, axis=0)

    return {
        "t_s": t_s,
        "q": q_arr,
        "dq": dq,
        "ddq": ddq,
        "xyz_m": xyz_arr,
        "gripper_closed": np.asarray(gripper_states, dtype=bool),
    }

def load_mesh(mesh_path: Path):
    mesh = trimesh.load_mesh(mesh_path)
    return np.asarray(mesh.vertices, dtype=float), np.asarray(mesh.faces, dtype=np.int64)


def load_robot_meshes():
    return [load_mesh(MESHES_DIR / name) for name in MESH_FILENAMES]


def add_robot(scene: Scene, robot, q, link_meshes, gripper_mesh=None):
    """Add every robot link at configuration `q`; `gripper_mesh` overrides the end-effector mesh."""
    fk_all = robot.fkine_all(q)
    for j, (verts, faces) in enumerate(link_meshes):
        if j == len(link_meshes) - 1 and gripper_mesh is not None:
            verts, faces = gripper_mesh
        scene.add_mesh(verts, faces, np.asarray(fk_all[j + 1].A), LINK_COLORS[j])


def _build_stand_mesh(t_valve: np.ndarray):
    p_bonnet = (t_valve @ np.array([0.0, 0.0, 0.115, 1.0]))[:3]
    p_floor = np.array([p_bonnet[0], p_bonnet[1], 0.0])
    p_mid = np.array([p_bonnet[0], p_bonnet[1], 0.50 * p_bonnet[2]])

    parts = [
        trimesh.creation.cylinder(radius=0.030, segment=(p_floor, p_bonnet), sections=24),
        trimesh.creation.cylinder(radius=0.095, segment=(p_floor, p_floor + [0.0, 0.0, 0.018]), sections=28),
        trimesh.creation.cylinder(radius=0.052, segment=(p_mid - [0.0, 0.0, 0.014], p_mid + [0.0, 0.0, 0.014]), sections=24),
    ]
    body = trimesh.creation.cylinder(radius=0.060, height=0.110, sections=24)
    body.apply_transform(t_valve @ SE3(0.0, 0.0, 0.115).A)
    parts.append(body)

    stand = trimesh.util.concatenate(parts)
    return np.asarray(stand.vertices, dtype=float), np.asarray(stand.faces, dtype=np.int64)


def trajectory_camera(width: int = 1600, height: int = 1300) -> Camera:
    return Camera(target=(0.30, 0.28, 0.45), elev_deg=22.0, azim_deg=-34.0, distance=4.0, fov_deg=36.0, width=width, height=height)


def save_trajectory_gif(
    q_traj,
    out_path: Path = Path("outputs/trajectory.gif"),
    step: int = 3,
    fps: int = 15,
    urdf_path: Path = URDF_PATH,
    gripper_closed=None,
    dt_s: float = 0.05,
) -> Path:
    q_arr = np.asarray(q_traj, dtype=float)
    gripper_mask = np.zeros(len(q_arr), dtype=bool) if gripper_closed is None else np.asarray(gripper_closed, dtype=bool)

    robot = load_robot(urdf_path)
    robot.base = SE3(0.0, 0.0, base_floor_offset)

    link_meshes = load_robot_meshes()
    gripper_open = load_mesh(GRIPPER_OPEN_MESH)
    gripper_closed_m = load_mesh(GRIPPER_CLOSED_MESH)
    valve_mesh = load_mesh(VALVE_MESH)

    grasp_idx = np.flatnonzero(gripper_mask)
    first_grasp = int(grasp_idx[0]) if grasp_idx.size > 0 else 0
    t_valve_engage = (
        SE3(0.0, 0.0, base_floor_offset).A
        @ forward_kinematics(q_arr[first_grasp])
        @ SE3(0.0, 0.0, VALVE_TOOL_OFFSET).A
    )

    t4_start = float(q_arr[first_grasp, 3])
    valve_angles = np.zeros(len(q_arr))
    ang = 0.0
    for i in range(len(q_arr)):
        if gripper_mask[i]:
            ang = float(q_arr[i, 3]) - t4_start
        valve_angles[i] = ang

    stand_mesh = _build_stand_mesh(t_valve_engage)
    # Tool centre point: between the fingertips, where the valve hub is held
    tcp_pts = np.vstack(
        [(forward_kinematics(q) @ np.array([0.0, 0.0, VALVE_TOOL_OFFSET, 1.0]))[:3] for q in q_arr]
    ) + np.array([0.0, 0.0, base_floor_offset])
    trail_len = max(2, int(round(TRAIL_SECONDS / dt_s)))
    indices = list(range(0, len(q_arr), step))
    if indices[-1] != len(q_arr) - 1:
        indices.append(len(q_arr) - 1)

    cam = trajectory_camera()
    frames = []
    for n, idx in enumerate(indices, start=1):
        print(f"\rRendering GIF frame {n}/{len(indices)}...", end="", flush=True)
        is_closed = bool(gripper_mask[idx])
        scene = Scene()
        scene.add_floor_grid(GRID_VALUES)
        scene.add_mesh(*stand_mesh, np.eye(4), STAND_COLOR)
        add_robot(scene, robot, q_arr[idx], link_meshes, gripper_closed_m if is_closed else gripper_open)
        t_valve = t_valve_engage @ SE3.Rz(float(valve_angles[idx])).A
        scene.add_mesh(*valve_mesh, t_valve, VALVE_COLOR)
        tail = tcp_pts[max(0, idx - trail_len) : idx + 1]
        if len(tail) > 1:
            fade = np.linspace(0.0, 1.0, len(tail)) ** 1.5
            scene.add_polyline(tail, TRAIL_RGB, radius_px=2.4, alphas=fade)
        frames.append(render(scene, cam).convert("RGB"))
    print()

    resolved_out = Path(out_path)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(
        resolved_out,
        save_all=True,
        append_images=frames[1:],
        duration=max(1, int(round(1000.0 / fps))),
        loop=0,
    )
    return resolved_out
