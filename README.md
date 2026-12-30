# VIGIL-RQ — MuJoCo Simulation Demo

Self-contained viewer repository to visually render the best trained **VIGIL-RQ** quadruped locomotion policy in the interactive **MuJoCo 3D viewer**.

No training scripts, TensorBoard logs, or extra checkpoints are included—just the robot model, CAD meshes, environment, viewer script, and the best saved policy (`checkpoints/best_model.zip`, mean evaluation reward **9,984.2** across 5 eval episodes).

---

## Prerequisites

- **Git** installed and available on your PATH
- **Python 3.10+** (recommended: Python 3.11–3.14; the checkpoint was saved with **Python 3.14.5**)
- **A graphical desktop session** with OpenGL support (required for the interactive 3D viewer window)
- **No GPU required** — inference runs on CPU (`device="cpu"`) at 50 Hz

---

## Setup Guide

> **AI / Automated Setup:** This repo includes a machine-readable [setup.yaml](setup.yaml) manifest with exact OS-specific setup, verification, and run commands so an AI assistant or automation tool can set up and launch the demo automatically.

### 1. Clone the repository

```bash
git clone https://github.com/Kart-0010-0101/Vigil-sims.git
cd Vigil-sims
```

> Make sure you run all subsequent commands from inside the `Vigil-sims` folder so `checkpoints/best_model.zip` resolves properly.

### 2. Create and activate a virtual environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```
*(If PowerShell blocks script activation, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once and retry.)*

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

### 3. Install dependencies

Upgrade `pip` first:
```bash
python -m pip install --upgrade pip
```

**Recommended (fast CPU-only install, avoids multi-GB CUDA downloads on Linux/Windows):**
```bash
pip install "torch>=2.8.0,<3.0.0" --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

**Or single-command install (uses default PyTorch wheel for your platform):**
```bash
pip install -r requirements.txt
```

#### Dependency notes (compatibility with `checkpoints/best_model.zip`)
The bundled policy was serialized with:
- `stable-baselines3==2.9.0`
- `torch==2.14.1+cpu`
- `gymnasium==1.4.0`
- `numpy==2.5.4`
- `cloudpickle==3.1.2`
- `mujoco==3.16.0`

`requirements.txt` pins safe major-version bounds (`numpy>=2.0.0,<3.0.0`, `torch>=2.8.0,<3.0.0`, `stable-baselines3>=2.9.0,<3.0.0`, `gymnasium>=1.0.0,<2.0.0`, `cloudpickle>=3.0.0`, `mujoco>=3.1.0`, `glfw`, `PyOpenGL`) so unpickling the checkpoint works reliably without `numpy._core` or SB3/PyTorch mismatch errors.

### 4. Verify the installation (optional)

Before opening the 3D window, confirm all imports and the checkpoint load cleanly:

```bash
python -c "import mujoco, mujoco.viewer, gymnasium, stable_baselines3, torch, numpy, cloudpickle, glfw, OpenGL; from stable_baselines3 import PPO; from quadruped_env import VigilRQEnv; PPO.load('checkpoints/best_model.zip', device='cpu'); e = VigilRQEnv(render_mode=None, domain_rand=False); e.reset(); e.close(); print('SETUP OK')"
```

You should see `SETUP OK`.

---

## Running the Demo

### Windows / Linux

```bash
# Default: 5 episodes
python eval_policy.py

# Render 10 episodes
python eval_policy.py --model checkpoints/best_model.zip --episodes 10

# Quick 1-episode preview
python eval_policy.py --episodes 1
```

### macOS

On macOS, MuJoCo's passive 3D viewer requires `mjpython` (installed automatically with the `mujoco` package):

```bash
mjpython eval_policy.py --model checkpoints/best_model.zip --episodes 5
```

### CLI Options

| Flag | Default | Description |
|------|---------|-------------|
| `--model` | `checkpoints/best_model.zip` | Path to a trained Stable-Baselines3 PPO `.zip` checkpoint |
| `--episodes` | `5` | Number of episodes to render sequentially |

---

## What to Expect

- Playback runs in real time at **50 Hz** (`0.02 s` per control step, 500 Hz physics with 10 substeps).
- Each episode runs up to **3,000 steps (60 seconds)** on an **11-stage agility course** (forward over ramps, lateral crab-walk across stairs, pivots, cone gate, rock bed, and reverse docking), or resets early if the robot falls (torso height `< 0.12 m` or roll/pitch `> 0.80 rad`).
- The terminal prints progress every 50 steps and announces each cleared checkpoint:
  ```text
  🎮 Loading model: checkpoints/best_model.zip
  🎬 Starting Episode 1/5...
     Step 0050 | Target: CP1: Walk Forward over Ramp 1 | Dist: 1.92m | Cmd: [Vx=+0.40, Vy=+0.00, Wz=+0.00] | Rew: 380.5
     🚩 Checkpoint 1 CLEARED! Advancing to: CP2: Shift Left across Stairs ...
  🏁 Episode 1 finished in 3000 steps. Cumulative Reward: ...
  ```

---

## 3D Viewer Controls

| Action | Control |
|--------|---------|
| Rotate camera | Left-click + drag |
| Zoom in / out | Right-click + drag (or scroll) |
| Pan camera | Middle-click + drag |
| Select body/link | Double-click link |
| Apply force / nudge robot | `Ctrl` + Right-click + drag |
| Pause / Resume | `Spacebar` |
| Exit viewer | `Esc` or close the window |

---

## Repository Contents

```text
Vigil-sims/
├── checkpoints/
│   └── best_model.zip   # Best trained PPO locomotion policy (~2.6 MB)
├── meshes/              # 34 CAD visual mesh files (.obj / .mtl, ~14 MB)
├── eval_policy.py       # Interactive MuJoCo 3D viewer runner
├── quadruped_env.py     # VIGIL-RQ Gymnasium environment (50 Hz control / 11-stage course)
├── vigil_rq.xml         # MuJoCo MJCF robot physics model
├── requirements.txt     # Minimal pinned runtime dependencies
├── setup.yaml           # Machine-readable one-click setup manifest for AI agents
├── .gitignore
└── README.md
```

---

## Troubleshooting

- **`Model not found: checkpoints/best_model.zip`**
  You are likely outside the repo directory. Run `cd Vigil-sims` first, or pass the full path with `--model`.
- **`RuntimeError: launch_passive requires that the Python script be run under mjpython on macOS`**
  Use `mjpython eval_policy.py` instead of `python eval_policy.py`.
- **`ModuleNotFoundError: No module named 'numpy._core'` or checkpoint load error**
  An older NumPy 1.x or Stable-Baselines3 environment is active. Activate a fresh virtual environment and reinstall with `pip install -r requirements.txt` so NumPy 2.x and SB3 2.9+ are used.
- **Viewer window fails to open / OpenGL or GLFW error**
  Ensure you are running on a machine with a GUI display (not a headless SSH session without X11/display forwarding) and up-to-date graphics drivers. On Linux, you may also need system OpenGL/GLFW libraries (e.g., `sudo apt install libgl1 libglfw3`).
- **`python` command not found**
  Try `python3` (macOS/Linux) or `py` (Windows) when creating your virtual environment.
- **Closing the viewer early**
  Press `Ctrl+C` in the terminal if the episode loop is still running after closing the window.
