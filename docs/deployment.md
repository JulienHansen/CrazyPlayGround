# Real-Drone Deployment

## Hardware requirements

Make sure you have the following available:

- A Crazyflie 2.1+
- A Lighthouse positioning deck
- 2-4 Lighthouse basestations V2.0 (recommended), or 2 Lighthouse basestations V1.0
- Crazyradio 2.0 or Crazyradio PA

## Setup

1. Install the Lighthouse positioning deck on the Crazyflie, following [Getting started with expansion decks](https://www.bitcraze.io/documentation/tutorials/getting-started-with-expansion-decks/).

2. Create a Python virtual environment on your machine for the deployment, either a conda venv or a [`uv`](https://docs.astral.sh/uv/getting-started/installation/) venv.

3. Install `cfclient` via pip or from source, following [Installation of the cfclient](https://www.bitcraze.io/documentation/repository/crazyflie-clients-python/master/installation/install/).

4. Install CrazyPlayGround from source with `pip install -e "source/CrazyPlayGround[deploy]"`.

5. Install the Crazyradio drivers and set up radio permissions, following the [Install drivers](https://www.bitcraze.io/documentation/tutorials/getting-started-with-crazyradio-2-0/#install-drivers) section of the Crazyradio 2.0 tutorial (Windows driver install / Linux udev permissions).

6. Install and configure the Lighthouse base stations' channel, if not already done.

7. Make sure the Crazyradio has the latest firmware installed, following [Getting started with the Crazyradio 2.0](https://www.bitcraze.io/documentation/tutorials/getting-started-with-crazyradio-2-0/).

8. If the Crazyflie isn't configured yet, plug it in over USB and configure it with the Crazyflie client: set it to 2 Mbit radio mode and note its address — you'll need this to connect to it via the Crazyradio.

9. Flash the firmware on the Crazyflie.

10. Follow the [Getting started with Lighthouse](https://www.bitcraze.io/documentation/tutorials/getting-started-with-lighthouse/) tutorial from "Wait for calibration of the base stations" through "Take off and fly" to calibrate the Lighthouse system and make your first test flight.

## Exporting a trained policy

The single-drone scripts (`execution/single_drone_exec/`) fly one file format: an ONNX policy, `policy.onnx`. They load no training library, so the same file also runs on other runtimes (onnxruntime, the Rust crates `ort` and `tract`, RKNN-Toolkit2 for an NPU).

- **New runs:** `scripts/skrl/train.py` and `scripts/orcax/train.py` write `<run>/exported/policy.onnx` (and `policy.json`) from the final policy when training ends.
- **Older runs:** convert a checkpoint once. Pick the final checkpoint: under a curriculum, `best_agent.pt` / `best.pkl` is usually an early policy.

```bash
python scripts/skrl/export.py logs/skrl/<dir>/<run>/checkpoints/agent_<step>.pt --check 4096
python scripts/orcax/export.py logs/orcax/<dir>/<run>/checkpoints/checkpoint.pkl --check 4096
```

`--check N` compares the file with the training library's own actions on N observations and fails above 1e-5. `-o DIR` writes `DIR/policy.onnx` and copies the run's `env.yaml` to `DIR/policy_params/env.yaml`, where the exec scripts look for it. A skrl checkpoint without its run's `params/agent.yaml` is exported with `--activation` (default `elu`) and skrl's scaler defaults, with a warning.

The file's contract, whatever the trainer:

| | |
|---|---|
| input `obs` | float32 `(B, obs_dim)`, raw observations: the normaliser is inside the graph |
| output `actions` | float32 `(B, act_dim)`, the deterministic action (Gaussian mean), not clamped |
| recurrent policies | also `state_in` → `state_out`, fed back each step and zeroed at the start of a flight |
| metadata | `obs_dim`, `act_dim`, `is_recurrent`, `source` (trainer, checkpoint and its sha256, run) |

The exec scripts check `obs_dim` and `act_dim` against the K, M and control mode of the run's `env.yaml` before connecting to the drone.

`execution/multi_drones_exec/` still loads skrl checkpoints (`agent_*.pt`) directly.

## Single-drone execution

For example, to run a policy trained for velocity-command hovering:

```bash
python exec_vel.py --checkpoint logs/skrl/hovering/<run>/exported/policy.onnx --uri radio://0/80/2M/E7E7E7E7E8
```

- Replace `E7E7E7E7E8` with your Crazyflie's actual radio address. Make sure `cfclient` isn't already connected to the Crazyflie before running the script — the radio link only supports one client at a time.
- `--target x y z` sets an initial hover target in world-frame coordinates (optional — if omitted, the drone hovers above its takeoff position).

```bash
python exec_vel.py --checkpoint logs/skrl/hovering/<run>/exported/policy.onnx --uri radio://0/80/2M/E7E7E7E7E8
```

`hover/exec_rate.py` flies a `Rate-Hovering` policy (body rates + thrust). It takes the same `--controller rl|pid`, `--duration`, `--obs-input-hist` / `--action-input-hist` and recording flags as `hover/exec_vel.py`, plus the thrust mapping: `--hover-thrust-pct` (default 77 %, measured on our drone) and `--min-thrust-pct`; the policy's full-thrust action is always cflib's 100 % (60000 PWM), with no cap. Both controllers take off with the high-level commander (0.5 m in 3 s, then 1 s to settle), so takeoff does not depend on `--hover-thrust-pct`. With `--controller pid`, the firmware position PID then flies to `--target`. Its rate and thrust commands are logged back into the same `cmd` columns as an RL flight.

<!-- execution/single_drone_exec/: hover, traj_tracking -->

### Trajectory tracking (single drone)

`execution/single_drone_exec/traj_tracking/exec_track.py` flies a `TrackingEnv` policy of any control mode; mode, scales and history come from the run's `params/env.yaml`.

```bash
python exec_track.py --checkpoint logs/skrl/<dir>/<run>/exported/policy.onnx --uri radio://0/40/2M/E7E7E7E7E8 \
    --record-path flights/track.parquet
```

| `control_mode` | Setpoint sent at 100 Hz |
|---|---|
| `position` | `send_position_setpoint(pos + a * max_position_delta)` |
| `velocity` | `send_velocity_world_setpoint(a * max_velocity)` |
| `attitude` | `send_setpoint_manual(..., rate=False)` |
| `body_rate` | `send_setpoint_manual(..., rate=True)` |

Takeoff, fly to the reference start, policy until Ctrl-C or `--duration` s, land.

- **Reference:** `--trajectory`, `--traj-speed` (constant, m/s; default: the middle of the run's `traj_speed_range`), `--traj-scale` (default 1.5 m). A value outside the training ranges flies with a warning. Runs trained before #96 stored `traj_speed_range` in rad/s: they fly here at a linear speed they never saw.
- **Fence:** laps closer than 0.2 m to the fence are refused (circle: scale ≤ 1.5); a breach flies back and lands. `--takeoff-height` must lie within the fence's heights.
- **Thrust (attitude, body_rate):** hover maps to `--hover-thrust-pct` (77), action floor to `--min-thrust-pct` (25).
- **Safety (attitude, body_rate):** flies back and lands on tilt > 45°, gyro > 270°/s or tracking error > 0.6 m.
- **History:** K frames and M past actions, as in the env. If `env.yaml` lacks one of the two, it takes its default (K=1, M=0) with a warning.
- **Policy without its `env.yaml`:** pass `--control-mode`, `--obs-input-hist` and `--action-input-hist`. A flag that disagrees with `env.yaml` is an error.
- **Recording:** one Parquet row per step: observation, action, setpoint, state, target, tracking error, IMU.
- The two-drone script (`execution/multi_drones_exec/traj_tracking/exec_vel.py`) only takes policies without history.

## Multi-drone execution

<!-- execution/multi_drones_exec/ -->

## Sim2real notes

To measure the radio delay, step response and velocity noise of the real drone, see `sim2real/README.md`.

<!-- known gaps, bodyrate control validation status -->
