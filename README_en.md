## Cave Growth Simulator

A grid-based cellular automaton that grows caves by combining Perlin-noise terrain with water erosion:

- **Terrain generation** – multi-octave Perlin noise (configurable resolution, octaves, persistence, lacunarity). The noise map is scaled into the `ground_min..ground_max` range to form the initial ground.
- **Ground erosion** – every step checks neighboring water cells (down, sideways, diagonals) and subtracts the configured erosion coefficients (`erosion_value_down`, `erosion_value_side`, `erosion_value_diagonal`).
- **Water automaton** – water cells keep a preferred horizontal direction (inertia), try to fall straight down, then diagonally, then sideways. When water reaches the bottom it evaporates, allowing new flow paths.

### Example output

The `example/` folder contains one recorded experiment (`simulation_0006.*`) with MP4 + final PNG.

![simulation_0006](example/simulation_0006_final.png)

### Setup

```bash
python3 -m venv .venv
. .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Run

```bash
python src/main.py
```

Key parameters live at the top of `src/main.py`:

- `view_enabled` – show the live matplotlib preview.
- `save_gif`, `save_mp4` – enable GIF / MP4 recording.
- `use_perlin_ground` plus the `perlin_*` block – switch between noise-generated terrain and flat fill.
- `erosion_value_*`, `move_*`, `height/width`, `steps`, `skip`, `fps` – control grid size, water behavior and erosion strength.

Outputs land in the `out/` directory with auto-incremented prefixes (`simulation_0000.*`, `simulation_0001.*`, …) so older runs are preserved.

