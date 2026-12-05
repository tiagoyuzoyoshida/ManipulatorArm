# 4-DOF R-R-P-R Mobile Manipulator

## Demo

<p align="center">
  <img src="./visualization/trajectory.gif" width="680" alt="Valve-opening trajectory">
</p>

## Introduction

This project was developed for an undergraduate Robotics course. The assignment was to design, model and simulate a manipulator with at least 3 degrees of freedom and at least one prismatic joint, mounted on a mobile platform, for an operational problem in the oil and gas industry (Petrobras).

Our manipulator is a 4-DOF R-R-P-R arm mounted on a 4WD inspection rover. It is meant for topside piping and vessels, where it opens valves and couples connectors.

<p align="center">
  <img src="./visualization/cad_overview.png" width="760" alt="CAD views">
</p>

## Repository structure

```text
├── assets/
│   ├── meshes/                     # STL meshes
│   │   ├── arm/                    # arm links and gripper (open/closed)
│   │   ├── base/                   # rover base
│   │   └── valve/                  # valve handwheel
│   └── urdf/manipulator.urdf       # URDF with link masses and inertias
├── visualization/
│   ├── cad_overview.png            # CAD views
│   ├── trajectory.gif              # valve-opening trajectory animation
│   └── dynamics.png                # joint position, velocity, acceleration and torque plots
└── manipulator_arm/
    ├── run_simulation.py           # command line entry point (fk, ik, trajectory, dynamics)
    ├── simulation/
    │   ├── robot_description.py    # dimensions, masses, inertias, URDF loader
    │   └── sim.py                  # Robotics Toolbox visualization
    ├── kinematics/
    │   ├── forward_kinematics.py   # forward kinematics (DH)
    │   └── inverse_kinematics.py   # analytical inverse kinematics and Jacobian
    ├── trajectory/
    │   ├── workspace_trajectory.py # Cartesian interpolation
    │   ├── traj_planner.py         # valve trajectory and GIF export
    │   └── render.py               # mesh renderer for the GIF
    └── dynamics/
        └── inverse_dynamics.py     # inverse dynamics (RNE) and plots
```

## Installation

Requires Python 3.11 or newer. Use one of the two options below.

With `pip`:

```bash
python3 -m venv .venv            # Windows: python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -e .
```

With [uv](https://docs.astral.sh/uv/):

```bash
uv sync
```

## Usage

Each command is given first for `pip` (with the virtual environment activated) and then for uv.

### Forward kinematics

Joint values are given as `theta1 theta2 d3 theta4` (degrees, degrees, meters, degrees). Without `--q`, the program asks for them in the terminal.

```bash
python manipulator_arm/run_simulation.py fk --q 40 -38 0.15 30
```

```bash
uv run python manipulator_arm/run_simulation.py fk --q 40 -38 0.15 30
```

### Inverse kinematics

The target is given as `x y z` in meters. Without `--xyz`, the program asks for it in the terminal.

```bash
python manipulator_arm/run_simulation.py ik --xyz 0.6392 0.5364 0.7371 --theta4 30
```

```bash
uv run python manipulator_arm/run_simulation.py ik --xyz 0.6392 0.5364 0.7371 --theta4 30
```

### Trajectory

Runs the valve-opening trajectory, planned in Cartesian space, in Robotics Toolbox. The arm aligns with the valve, extends the prismatic joint, grasps the handwheel, turns it 90 degrees, then releases and retracts. The backend can be `pyplot` or `swift`, and the animation is also saved to `outputs/trajectory.gif`.

```bash
python manipulator_arm/run_simulation.py trajectory --backend pyplot
```

```bash
uv run python manipulator_arm/run_simulation.py trajectory --backend pyplot
```

### Dynamics

Computes the joint torques and forces along the trajectory with recursive Newton-Euler and plots position, velocity, acceleration and torque for each joint. The figure is saved to `outputs/dynamics.png`.

```bash
python manipulator_arm/run_simulation.py dynamics --show
```

```bash
uv run python manipulator_arm/run_simulation.py dynamics --show
```

<p align="center">
  <img src="./visualization/dynamics.png" width="820" alt="Joint dynamics along the trajectory">
</p>
