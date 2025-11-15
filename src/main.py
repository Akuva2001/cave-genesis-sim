from __future__ import annotations

import configparser
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np


@dataclass(frozen=True)
class GridConfig:
    width: int
    height: int
    surface_fraction: float


@dataclass(frozen=True)
class NoiseConfig:
    karst_seed: int
    karst_sites: int
    flow_seed: int
    flow_sites: int


@dataclass(frozen=True)
class RockConfig:
    strength_min: float
    strength_max: float
    karst_softening: float


@dataclass(frozen=True)
class SimulationConfig:
    time_steps: int
    rain_rate: float
    rain_columns: Sequence[int]
    rain_variability: float
    rain_active_fraction: float
    erosion_rate: float
    evaporation_rate: float
    water_retention: float
    bottom_leak_rate: float
    frame_interval: int


@dataclass(frozen=True)
class VisualizationConfig:
    water_color: Tuple[float, float, float]
    cavity_color: Tuple[float, float, float]
    surface_color: Tuple[float, float, float]
    rock_color_min: Tuple[float, float, float]
    rock_color_max: Tuple[float, float, float]
    background_color: Tuple[float, float, float]
    fps: int
    show_animation: bool


@dataclass(frozen=True)
class OutputConfig:
    gif_path: Path
    final_image_path: Path


@dataclass(frozen=True)
class Settings:
    grid: GridConfig
    noise: NoiseConfig
    rock: RockConfig
    simulation: SimulationConfig
    visualization: VisualizationConfig
    output: OutputConfig


def hex_to_rgb(value: str) -> Tuple[float, float, float]:
    value = value.strip()
    if not value.startswith("#"):
        raise ValueError(f"Color '{value}' must start with '#'")
    value = value[1:]
    if len(value) != 6:
        raise ValueError(f"Color '{value}' must be in RRGGBB format")
    r = int(value[0:2], 16) / 255.0
    g = int(value[2:4], 16) / 255.0
    b = int(value[4:6], 16) / 255.0
    return r, g, b


def load_config(config_path: Path) -> Settings:
    if not config_path.exists():
        raise FileNotFoundError(f"Configuration file not found: {config_path}")

    project_root = config_path.parents[1]
    parser = configparser.ConfigParser()
    parser.read(config_path)

    surface_fraction = parser.getfloat("grid", "surface_fraction", fallback=0.2)
    grid = GridConfig(
        width=parser.getint("grid", "width", fallback=100),
        height=parser.getint("grid", "height", fallback=100),
        surface_fraction=float(np.clip(surface_fraction, 0.0, 0.9)),
    )

    noise = NoiseConfig(
        karst_seed=parser.getint("noise", "karst_seed", fallback=42),
        karst_sites=parser.getint("noise", "karst_sites", fallback=24),
        flow_seed=parser.getint("noise", "flow_seed", fallback=123),
        flow_sites=parser.getint("noise", "flow_sites", fallback=32),
    )

    rock = RockConfig(
        strength_min=parser.getfloat("rock", "strength_min", fallback=1.0),
        strength_max=parser.getfloat("rock", "strength_max", fallback=6.0),
        karst_softening=parser.getfloat("rock", "karst_softening", fallback=3.0),
    )

    rain_columns_value = parser.get("simulation", "rain_columns", fallback="all")
    rain_variability = parser.getfloat("simulation", "rain_variability", fallback=0.3)
    rain_active_fraction = parser.getfloat("simulation", "rain_active_fraction", fallback=0.45)
    bottom_leak_rate = parser.getfloat("simulation", "bottom_leak_rate", fallback=0.08)
    rain_columns = parse_rain_columns(rain_columns_value, grid.width)

    simulation = SimulationConfig(
        time_steps=parser.getint("simulation", "time_steps", fallback=400),
        rain_rate=parser.getfloat("simulation", "rain_rate", fallback=0.8),
        rain_columns=rain_columns,
        rain_variability=max(0.0, rain_variability),
        rain_active_fraction=float(np.clip(rain_active_fraction, 0.0, 1.0)),
        erosion_rate=parser.getfloat("simulation", "erosion_rate", fallback=0.05),
        evaporation_rate=max(0.0, parser.getfloat("simulation", "evaporation_rate", fallback=0.0)),
        water_retention=float(np.clip(parser.getfloat("simulation", "water_retention", fallback=0.99), 0.0, 1.0)),
        bottom_leak_rate=max(0.0, bottom_leak_rate),
        frame_interval=max(1, parser.getint("simulation", "frame_interval", fallback=2)),
    )

    visualization = VisualizationConfig(
        water_color=hex_to_rgb(parser.get("visualization", "water_color", fallback="#4da6ff")),
        cavity_color=hex_to_rgb(parser.get("visualization", "cavity_color", fallback="#ffffff")),
        surface_color=hex_to_rgb(parser.get("visualization", "surface_color", fallback="#c7d0d9")),
        rock_color_min=hex_to_rgb(parser.get("visualization", "rock_color_min", fallback="#f4e3c3")),
        rock_color_max=hex_to_rgb(parser.get("visualization", "rock_color_max", fallback="#6b4226")),
        background_color=hex_to_rgb(parser.get("visualization", "background_color", fallback="#1c1c1c")),
        fps=parser.getint("visualization", "fps", fallback=20),
        show_animation=parser.getboolean("visualization", "show_animation", fallback=True),
    )

    gif_path = resolve_output_path(parser.get("output", "gif_path", fallback="out/cave_growth.gif"), project_root)
    final_image_path = resolve_output_path(parser.get("output", "final_image_path", fallback="out/cave_final.png"), project_root)

    output = OutputConfig(gif_path=gif_path, final_image_path=final_image_path)

    return Settings(grid=grid, noise=noise, rock=rock, simulation=simulation, visualization=visualization, output=output)


def resolve_output_path(path_value: str, root: Path) -> Path:
    path = Path(path_value.strip())
    if not path.is_absolute():
        path = root / path
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def make_versioned_path(base_path: Path) -> Path:
    parent = base_path.parent
    parent.mkdir(parents=True, exist_ok=True)
    stem = base_path.stem
    suffix = base_path.suffix

    pattern = re.compile(rf"^{re.escape(stem)}_(\d+){re.escape(suffix)}$")
    indices: List[int] = []
    if base_path.exists():
        indices.append(0)
    for candidate in parent.glob(f"{stem}_*{suffix}"):
        match = pattern.match(candidate.name)
        if match:
            indices.append(int(match.group(1)))

    next_index = max(indices, default=0) + 1
    return parent / f"{stem}_{next_index:03d}{suffix}"


def parse_rain_columns(value: str, width: int) -> List[int]:
    value = value.strip().lower()
    if value == "all":
        return list(range(1, max(1, width - 1)))
    columns: List[int] = []
    for part in value.split(","):
        part = part.strip()
        if not part:
            continue
        try:
            idx = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid rain column '{part}'") from exc
        if idx <= 0 or idx >= width - 1:
            raise ValueError(f"Rain column index {idx} must be inside [1, {width-2}] to avoid boundary walls")
        columns.append(idx)
    if not columns:
        raise ValueError("At least one rain column must be specified")
    return sorted(set(columns))


def select_rain_columns(rng: np.random.Generator, columns: Sequence[int], fraction: float) -> List[int]:
    if not columns:
        return []
    if fraction >= 1.0:
        return list(columns)
    fraction = float(np.clip(fraction, 0.0, 1.0))
    count = max(1, int(math.ceil(len(columns) * fraction)))
    count = min(count, len(columns))
    if count == len(columns):
        return list(columns)
    chosen = rng.choice(columns, size=count, replace=False)
    return sorted(int(idx) for idx in np.atleast_1d(chosen))


def generate_voronoi_assignments(height: int, width: int, points: np.ndarray) -> np.ndarray:
    grid_y, grid_x = np.indices((height, width))
    diff_y = grid_y[..., None] - points[:, 0]
    diff_x = grid_x[..., None] - points[:, 1]
    dist_sq = diff_y ** 2 + diff_x ** 2
    return np.argmin(dist_sq, axis=-1)


def create_karst_field(grid: GridConfig, noise: NoiseConfig) -> np.ndarray:
    rng = np.random.default_rng(noise.karst_seed)
    points = rng.uniform(low=[0.0, 0.0], high=[grid.height, grid.width], size=(noise.karst_sites, 2))
    assignments = generate_voronoi_assignments(grid.height, grid.width, points)
    site_values = rng.random(noise.karst_sites)
    field = site_values[assignments]
    field_min = float(field.min())
    field_max = float(field.max())
    if field_max - field_min < 1e-6:
        return np.zeros_like(field)
    return (field - field_min) / (field_max - field_min)


def create_flow_field(grid: GridConfig, noise: NoiseConfig) -> np.ndarray:
    rng = np.random.default_rng(noise.flow_seed)
    points = rng.uniform(low=[0.0, 0.0], high=[grid.height, grid.width], size=(noise.flow_sites, 2))
    assignments = generate_voronoi_assignments(grid.height, grid.width, points)
    angles = rng.uniform(-np.pi / 2, np.pi / 2, size=noise.flow_sites)
    horizontal = np.sin(angles)
    vertical = np.clip(np.cos(angles) + 0.6, 0.25, None)
    vectors = np.stack((vertical, horizontal), axis=1)
    norms = np.linalg.norm(vectors, axis=1, keepdims=True)
    vectors = np.divide(vectors, norms, where=norms > 0, out=np.zeros_like(vectors))
    field = vectors[assignments]
    return field.astype(np.float32)


def initialize_rock(settings: Settings, karst_field: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    grid = settings.grid
    rock_cfg = settings.rock
    surface_rows = max(1, int(grid.surface_fraction * grid.height))
    surface_mask = np.zeros((grid.height, grid.width), dtype=bool)
    surface_mask[:surface_rows, :] = True

    boundary_mask = np.zeros((grid.height, grid.width), dtype=bool)
    boundary_mask[:, 0] = True
    boundary_mask[:, -1] = True
    boundary_mask[-1, :] = True

    destroyable_mask = ~boundary_mask
    destroyable_mask[:surface_rows, :] = False

    rock = np.full((grid.height, grid.width), rock_cfg.strength_max, dtype=np.float32)
    strength_range = max(rock_cfg.strength_max - rock_cfg.strength_min, 1e-6)
    karst_influence = np.power(karst_field.astype(np.float32), 0.65, dtype=np.float32)
    rock[:] = rock_cfg.strength_min + strength_range * (1.0 - karst_influence)
    erosion_multiplier = 1.0 + karst_influence * rock_cfg.karst_softening

    rock[surface_mask] = 0.0
    rock[boundary_mask] = rock_cfg.strength_max * 10.0

    initial_rock = rock.copy()
    return rock, erosion_multiplier, surface_mask, boundary_mask, destroyable_mask, initial_rock


def inject_water(
    water: np.ndarray,
    rock: np.ndarray,
    surface_rows: int,
    rain_columns: Sequence[int],
    amount_per_column: float,
) -> None:
    height, width = water.shape
    for column in rain_columns:
        if column < 0 or column >= width:
            continue
        row = surface_rows
        while row < height and rock[row, column] <= 0:
            row += 1
        if row >= height:
            continue
        water[row, column] += amount_per_column


def erode_rock(
    rock: np.ndarray,
    water: np.ndarray,
    erosion_multiplier: np.ndarray,
    destroyable_mask: np.ndarray,
    erosion_rate: float,
) -> None:
    mask = (water > 0.0) & (rock > 0.0) & destroyable_mask
    if not np.any(mask):
        return
    erosion = erosion_rate * water[mask] * erosion_multiplier[mask]
    rock[mask] = np.maximum(0.0, rock[mask] - erosion.astype(np.float32))
    nearly_open = (rock <= 0.05) & destroyable_mask
    if np.any(nearly_open):
        rock[nearly_open] = 0.0


def compute_open_mask(rock: np.ndarray, surface_mask: np.ndarray, boundary_mask: np.ndarray) -> np.ndarray:
    open_mask = (rock <= 0.0) | surface_mask
    open_mask[boundary_mask] = False
    return open_mask


def flow_water(
    water: np.ndarray,
    flow_vectors: np.ndarray,
    rock: np.ndarray,
    open_mask: np.ndarray,
    destroyable_mask: np.ndarray,
) -> np.ndarray:
    height, width = water.shape
    next_water = np.zeros_like(water)

    for i in range(height - 1, -1, -1):
        for j in range(width):
            amount = water[i, j]
            if amount <= 0.0:
                continue

            vector = flow_vectors[i, j]
            downward: List[Tuple[int, int, float]] = []
            for di, dj in ((1, 0), (1, -1), (1, 1)):
                ni = i + di
                nj = j + dj
                if ni >= height or nj < 0 or nj >= width:
                    continue
                if not open_mask[ni, nj]:
                    continue
                weight = 1.0 + 0.5 * max(0.0, float(vector[0]))
                if dj == -1:
                    weight *= 1.0 + max(0.0, -float(vector[1]))
                elif dj == 1:
                    weight *= 1.0 + max(0.0, float(vector[1]))
                downward.append((ni, nj, weight))

            if downward:
                total_weight = sum(w for _, _, w in downward) or 1.0
                for ni, nj, weight in downward:
                    next_water[ni, nj] += amount * (weight / total_weight)
                continue

            slope_targets: List[Tuple[int, int, float]] = []
            if destroyable_mask[i, j] and rock[i, j] > 0.0:
                current_height = float(rock[i, j])
                for dj in (-1, 1):
                    ni = i
                    nj = j + dj
                    if nj < 0 or nj >= width:
                        continue
                    if not destroyable_mask[ni, nj]:
                        continue
                    neighbor_height = float(rock[ni, nj])
                    if neighbor_height <= 0.0:
                        slope_targets.append((ni, nj, current_height + 1.0))
                    elif neighbor_height + 0.15 < current_height:
                        slope_targets.append((ni, nj, current_height - neighbor_height))
            if slope_targets:
                adjusted: List[Tuple[int, int, float]] = []
                for ni, nj, weight in slope_targets:
                    direction_bonus = 1.0
                    if nj < j:
                        direction_bonus += max(0.0, -float(vector[1]))
                    elif nj > j:
                        direction_bonus += max(0.0, float(vector[1]))
                    adjusted.append((ni, nj, weight * direction_bonus))
                total_weight = sum(w for _, _, w in adjusted) or 1.0
                flow_amount = amount * 0.85
                remaining = amount - flow_amount
                for ni, nj, weight in adjusted:
                    next_water[ni, nj] += flow_amount * (weight / total_weight)
                next_water[i, j] += remaining
                continue

            lateral: List[Tuple[int, int, float]] = []
            for dj in (-1, 1):
                ni = i
                nj = j + dj
                if nj < 0 or nj >= width:
                    continue
                if not open_mask[ni, nj]:
                    continue
                weight = 1.0
                if dj == -1:
                    weight += max(0.0, -float(vector[1]))
                else:
                    weight += max(0.0, float(vector[1]))
                lateral.append((ni, nj, weight))

            if lateral:
                total_weight = sum(w for _, _, w in lateral) or 1.0
                flow_portion = amount * 0.6
                remaining = amount - flow_portion
                for ni, nj, weight in lateral:
                    next_water[ni, nj] += flow_portion * (weight / total_weight)
                next_water[i, j] += remaining
            else:
                next_water[i, j] += amount

    return next_water


def drain_bottom(
    water: np.ndarray,
    open_mask: np.ndarray,
    boundary_mask: np.ndarray,
    leak_rate: float,
) -> None:
    if leak_rate <= 0.0:
        return
    if water.size == 0:
        return
    drain_row = water.shape[0] - 2
    if drain_row < 0:
        return
    leak_mask = open_mask[drain_row] & ~boundary_mask[drain_row]
    if not np.any(leak_mask):
        return
    water_slice = water[drain_row, leak_mask]
    water[drain_row, leak_mask] = np.maximum(0.0, water_slice - leak_rate)


def render_frame(
    rock: np.ndarray,
    initial_rock: np.ndarray,
    water: np.ndarray,
    surface_mask: np.ndarray,
    boundary_mask: np.ndarray,
    settings: Settings,
) -> np.ndarray:
    vis = settings.visualization
    frame = np.empty(rock.shape + (3,), dtype=np.float32)
    frame[:] = vis.background_color

    rock_mask = (rock > 0.0) & ~surface_mask & ~boundary_mask
    cavity_mask = (rock <= 0.0) & ~surface_mask & ~boundary_mask

    if np.any(rock_mask):
        safe_initial = np.where(initial_rock > 0.0, initial_rock, 1.0)
        hardness = np.clip(rock / safe_initial, 0.0, 1.0)
        hardness = np.power(hardness, 0.9, dtype=np.float32)
        frame[rock_mask] = lerp_color(vis.rock_color_min, vis.rock_color_max, hardness[rock_mask])

    if np.any(cavity_mask):
        frame[cavity_mask] = vis.cavity_color

    frame[surface_mask] = vis.surface_color

    water_mask = water > 0.01
    if np.any(water_mask):
        max_visual = max(float(np.percentile(water[water_mask], 95)), 1e-3)
        alpha = np.clip(water / max_visual, 0.0, 1.0)
        frame[water_mask] = blend_colors(frame[water_mask], vis.water_color, alpha[water_mask])

    frame[boundary_mask] = vis.rock_color_max
    return frame


def lerp_color(color_a: Tuple[float, float, float], color_b: Tuple[float, float, float], t: np.ndarray) -> np.ndarray:
    a = np.asarray(color_a, dtype=np.float32)
    b = np.asarray(color_b, dtype=np.float32)
    return a + (b - a) * t[..., None]


def blend_colors(base: np.ndarray, overlay_color: Tuple[float, float, float], alpha: np.ndarray) -> np.ndarray:
    overlay = np.asarray(overlay_color, dtype=np.float32)
    alpha = alpha[..., None]
    return overlay * alpha + base * (1.0 - alpha)


def simulate(settings: Settings) -> Tuple[List[np.ndarray], np.ndarray]:
    grid = settings.grid
    sim = settings.simulation
    surface_rows = max(1, int(grid.surface_fraction * grid.height))

    karst_field = create_karst_field(grid, settings.noise)
    flow_vectors = create_flow_field(grid, settings.noise)
    rock, erosion_multiplier, surface_mask, boundary_mask, destroyable_mask, initial_rock = initialize_rock(settings, karst_field)

    water = np.zeros((grid.height, grid.width), dtype=np.float32)
    frames: List[np.ndarray] = []
    rng = np.random.default_rng()

    for step in range(sim.time_steps):
        variability = sim.rain_variability
        rain_factor = 1.0
        if variability > 0.0:
            rain_factor += rng.uniform(-variability, variability)
            rain_factor = max(0.0, rain_factor)
        active_columns = select_rain_columns(rng, sim.rain_columns, sim.rain_active_fraction)
        if active_columns:
            inject_water(water, rock, surface_rows, active_columns, sim.rain_rate * rain_factor)

        erode_rock(rock, water, erosion_multiplier, destroyable_mask, sim.erosion_rate)

        open_mask = compute_open_mask(rock, surface_mask, boundary_mask)
        moved_water = flow_water(water, flow_vectors, rock, open_mask, destroyable_mask)
        water = moved_water
        if sim.water_retention < 1.0:
            water *= sim.water_retention
        if sim.evaporation_rate > 0.0:
            water = np.clip(water - sim.evaporation_rate, 0.0, None)
        if sim.bottom_leak_rate > 0.0:
            drain_bottom(water, open_mask, boundary_mask, sim.bottom_leak_rate)

        if step % sim.frame_interval == 0 or step == sim.time_steps - 1:
            frame = render_frame(rock, initial_rock, water, surface_mask, boundary_mask, settings)
            frames.append(frame)

    final_frame = frames[-1] if frames else render_frame(rock, initial_rock, water, surface_mask, boundary_mask, settings)
    return frames, final_frame


def save_outputs(frames: List[np.ndarray], final_frame: np.ndarray, settings: Settings) -> None:
    if not frames:
        raise ValueError("No frames generated for animation")

    vis = settings.visualization

    fig, ax = plt.subplots(figsize=(settings.grid.width / 25, settings.grid.height / 25))
    fig.patch.set_facecolor(vis.background_color)
    ax.set_axis_off()

    image = ax.imshow(frames[0], animated=True, interpolation="nearest")

    def update(frame_index: int):
        image.set_data(frames[frame_index])
        return (image,)

    interval_ms = 1000 / max(1, vis.fps)
    animation = FuncAnimation(
        fig,
        update,
        frames=len(frames),
        interval=interval_ms,
        blit=True,
        repeat=False,
    )

    gif_path = make_versioned_path(settings.output.gif_path)
    image_path = make_versioned_path(settings.output.final_image_path)

    animation.save(gif_path, writer="pillow", fps=vis.fps, savefig_kwargs={"facecolor": vis.background_color})
    plt.imsave(image_path, final_frame, vmin=0.0, vmax=1.0)
    print(f"Saved animation to {gif_path}")
    print(f"Saved final frame to {image_path}")

    if vis.show_animation:
        plt.show()
    else:
        plt.close(fig)


def main() -> None:
    project_root = Path(__file__).resolve().parents[1]
    config_path = project_root / "params" / "simulation.ini"
    settings = load_config(config_path)
    frames, final_frame = simulate(settings)
    save_outputs(frames, final_frame, settings)


if __name__ == "__main__":
    main()