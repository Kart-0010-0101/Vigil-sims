# VIGIL-RQ — MuJoCo Simulation Viewer

Minimal viewer repository to visually render the best trained **VIGIL-RQ** quadruped locomotion policy (`checkpoints/best_model.zip`) in the MuJoCo 3D viewer.

> **Includes only what's needed for playback:** `eval_policy.py`, `quadruped_env.py`, `vigil_rq.xml`, `meshes/`, and `checkpoints/best_model.zip` (highest mean evaluation reward: **9,984.2** across 5 eval episodes).

## Quick Start

### 1. Clone the repo
```bash
git clone https://github.com/Kart-0010-0101/Vigil-sims.git
cd Vigil-sims
```

### 2. Install dependencies
*(CPU-only PyTorch is plenty for live playback—no GPU required.)*

```bash
pip install -r requirements.txt
```

### 3. Render 5–10 episodes visually
```bash
# Default: 5 episodes
python eval_policy.py

# Or render 10 episodes
python eval_policy.py --model checkpoints/best_model.zip --episodes 10
```

## Viewer Controls
- **Left-click + drag:** Rotate camera
- **Right-click + drag:** Zoom
- **Middle-click + drag:** Pan
- **Ctrl + Right-click + drag:** Apply force to robot
- **Spacebar:** Pause / Resume
- **Esc / close window:** Exit
