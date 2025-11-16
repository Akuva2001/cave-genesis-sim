from __future__ import annotations

import re
from contextlib import ExitStack
from pathlib import Path

import imageio.v2 as imageio  # type: ignore
import matplotlib.pyplot as plt
import numpy as np
from numba import njit
from perlin2d import generate_fractal_noise_2d
import random

erosion_value_down=4; erosion_value_side=4; erosion_value_diagonal=1
move_depth=2
move_width=2
move_height=0
move_h_width=0
view_enabled = True  # disable to skip on-screen preview and only save outputs
# save_gif = True
# save_mp4 = False
save_gif = False
save_mp4 = True

# height, width = 500, 700
height, width = 1000, 1400
# height, width = 100, 140
steps = 10000
skip = 100
fps = 20
interval = 1000//fps
field_ground = np.zeros((height, width), dtype=np.float32)
field_water = np.zeros((height, width), dtype=np.bool)
field_moved = np.zeros_like(field_water)
field_inertia = np.zeros((height, width), dtype=np.int8)
use_moved_mat = False
color_field = np.zeros((height, width, 3), dtype=np.uint8)
ground_level = int(width*0.1)
ground_min = 1
ground_max = 400
out_dir = "out"
background_color = np.array([255, 255, 255], dtype=np.uint8)
color_water = np.array([100, 128, 255], dtype=np.uint8)
color_water_dark = np.array([75, 75, 128], dtype=np.uint8)
color_ground_min = np.array([200, 128, 128], dtype=np.uint8)
color_ground_max = np.array([100, 70, 70], dtype=np.uint8)
# view_inertia = True
# view_moved = True
view_inertia = False
view_moved = False
use_perlin_ground = True  # toggle between flat fill and Perlin noise terrain
perlin_res_x = 8          # base noise period count along X (must divide generated shape)
perlin_res_y = 4         # base noise period count along Y (must divide generated shape)
perlin_octaves = 8        # number of stacked noise octaves
perlin_persistence = 0.7  # amplitude multiplier between octaves
perlin_lacunarity = 2     # frequency multiplier between octaves
perlin_tileable_x = False # whether noise wraps seamlessly along X
perlin_tileable_y = False # whether noise wraps seamlessly along Y
perlin_seed = random.randint(1, 10000)  # each run picks a seed unless overridden
color_inertia_zero_light = np.array([255, 255, 150], dtype=np.uint8)
color_inertia_zero_dark = np.array([170, 170, 40], dtype=np.uint8)
color_inertia_pos_light = np.array([255, 200, 120], dtype=np.uint8)
color_inertia_pos_dark = np.array([180, 100, 20], dtype=np.uint8)
color_inertia_neg_light = np.array([140, 255, 160], dtype=np.uint8)
color_inertia_neg_dark = np.array([0, 128, 0], dtype=np.uint8)

def gen_move_vectors(depth=4, width=3, height=3, h_width=3):
    if h_width is None:
        h_width = width
    vv = []
    for i in range(1, depth):
        vv += [[i, 0, 0]]
    for i in range(1, width):
        for j in range(depth-1, -1, -1):
            vv += [[j, 1, i]]
    for i in range(1, height):
        for j in range(h_width-1, -1, -1):
            vv += [[-i, 1, j]]
        vv += [[-i, 0, 0]]
    vv += [[0, -1, 1]]
    # print(vv)
    return np.array(vv, dtype=np.int8)

MOVE_VECTORS = gen_move_vectors(move_depth, move_width, move_height, move_h_width)
print(MOVE_VECTORS)


def _next_multiple(value, step):
    if step <= 0:
        return value
    return ((value + step - 1) // step) * step


def _next_run_prefix(directory: Path, prefix: str = "simulation") -> str:
    max_idx = -1
    pattern = re.compile(rf"{re.escape(prefix)}_(\d+)")
    for path in directory.glob(f"{prefix}_*"):
        match = pattern.match(path.stem)
        if match:
            max_idx = max(max_idx, int(match.group(1)))
    return f"{prefix}_{max_idx + 1:04d}"


@njit(cache=True)
def draw_circle(field, center, rad, value):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if (i - center[0])**2 + (j - center[1])**2 <= rad**2:
                field[i, j] = value

@njit(cache=True)
def draw_rectangle(field, center, height, width, value):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if i > center[0] - height//2 and i < center[0] + height//2 and j > center[1] - width//2 and j < center[1] + width//2:
                field[i, j] = value

@njit(cache=True)
def fill_ground(field, value, ground_level):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if i > ground_level:
                field[i,j] = value


def fill_ground_perlin(field, ground_level, ground_min, ground_max):
    required_y = max(1, int(perlin_res_y * (perlin_lacunarity ** (perlin_octaves - 1))))
    required_x = max(1, int(perlin_res_x * (perlin_lacunarity ** (perlin_octaves - 1))))
    noise_h = _next_multiple(field.shape[0], required_y)
    noise_w = _next_multiple(field.shape[1], required_x)

    rng_state = None
    if perlin_seed is not None:
        rng_state = np.random.get_state()
        np.random.seed(perlin_seed)
    noise = generate_fractal_noise_2d(
        (noise_h, noise_w),
        (perlin_res_y, perlin_res_x),
        octaves=perlin_octaves,
        persistence=perlin_persistence,
        lacunarity=perlin_lacunarity,
        tileable=(perlin_tileable_y, perlin_tileable_x),
    )
    if rng_state is not None:
        np.random.set_state(rng_state)

    noise = noise[: field.shape[0], : field.shape[1]]
    noise_min = noise.min()
    noise_max = noise.max()
    if noise_max - noise_min < 1e-9:
        noise_norm = np.zeros_like(noise)
    else:
        noise_norm = (noise - noise_min) / (noise_max - noise_min)
    scaled = ground_min + noise_norm * (ground_max - ground_min)
    field[:, :] = 0
    if ground_level < field.shape[0]:
        field[ground_level:, :] = scaled[ground_level:, :]


@njit(cache=True)
def fields_to_color(color_field, field_ground, field_water, field_moved, field_inertia,
                    background_color, color_water_light, color_water_dark,
                    color_ground_min, color_ground_max, color_inertia_zero_light,
                    color_inertia_zero_dark, color_inertia_pos_light, color_inertia_pos_dark,
                    color_inertia_neg_light, color_inertia_neg_dark, ground_max,
                    view_inertia, view_moved):
    h, w = field_ground.shape
    inv_ground_max = 0.0
    if ground_max > 0:
        inv_ground_max = 1.0 / ground_max

    for i in range(h):
        for j in range(w):
            for c in range(3):
                color_field[i, j, c] = background_color[c]

            if field_ground[i, j] > 0 and ground_max > 0:
                gamma = field_ground[i, j] * inv_ground_max
                if gamma < 0.0:
                    gamma = 0.0
                elif gamma > 1.0:
                    gamma = 1.0
                for c in range(3):
                    value = float(color_ground_min[c]) * (1.0 - gamma) + float(color_ground_max[c]) * gamma
                    value_int = int(value + 0.5)
                    if value_int < 0:
                        value_int = 0
                    elif value_int > 255:
                        value_int = 255
                    color_field[i, j, c] = value_int

            if field_water[i, j]:
                light_color = color_water_light
                dark_color = color_water_dark

                if view_inertia:
                    inertia = field_inertia[i, j]
                    if inertia == 0:
                        light_color = color_inertia_zero_light
                        dark_color = color_inertia_zero_dark
                    elif inertia > 0:
                        light_color = color_inertia_pos_light
                        dark_color = color_inertia_pos_dark
                    else:
                        light_color = color_inertia_neg_light
                        dark_color = color_inertia_neg_dark

                use_dark = view_moved and field_moved[i, j]
                chosen = dark_color if use_dark else light_color
                for c in range(3):
                    color_field[i, j, c] = chosen[c]


@njit(cache=True)
def _try_move(field_ground, field_water, field_moved, field_inertia, h, w, src_i, src_j, dst_i, dst_j, inertia_value, use_moved_mat):
    if dst_i >= h:
        field_water[src_i, src_j] = False
        if use_moved_mat:
            field_moved[src_i, src_j] = False
        field_inertia[src_i, src_j] = 0
        return True
    
    if dst_i < 0 or dst_i >= h or dst_j < 0 or dst_j >= w:
        return False
    if field_ground[dst_i, dst_j] > 0:
        return False
    if field_water[dst_i, dst_j]:
        return False
    if field_moved[src_i, src_j]:
        return False
    
    field_water[dst_i, dst_j] = True
    field_water[src_i, src_j] = False
    if use_moved_mat:
        field_moved[dst_i, dst_j] = True
        field_moved[src_i, src_j] = False
    field_inertia[dst_i, dst_j] = inertia_value
    field_inertia[src_i, src_j] = 0
    return True

@njit(cache=True)
def _cell_is_empty(field_ground, field_water, field_moved, field_inertia, h, w, src_i, src_j):
    if src_i < 0 or src_i >= h or src_j < 0 or src_j >= w:
        return False
    if field_ground[src_i, src_j] > 0:
        return False
    if field_water[src_i, src_j]:
        return False
    # if field_moved[src_i, src_j]:
    #     return False
    return True

@njit(cache=True)
def simulate_water(field_ground, field_water, field_moved, field_inertia, move_vectors, use_moved_mat):
    h, w = field_ground.shape

    for i in range(h):
        for j in range(w):
            field_moved[i, j] = False
    found_water = False
    reverse_flag = np.random.random() < 0.5
    for i in range(h - 1, -1, -1):
        for j in (range(w) if reverse_flag else range(w - 1, -1, -1)):
            if field_water[i, j] and not field_moved[i, j]:
                found_water = True
                direction = int(field_inertia[i, j])
                if direction == 0:
                    if np.random.random() < 0.5:
                        direction = -1
                    else:
                        direction = 1
                    if not _cell_is_empty(field_ground, field_water, field_moved, field_inertia, h, w, i, j + direction):
                        direction = -direction

                moved = False
                for k in range(move_vectors.shape[0]):
                    di = int(move_vectors[k, 0])
                    dj_base = int(move_vectors[k, 1])
                    scale = int(move_vectors[k, 2])
                    dj = 0
                    inertia_value = 0
                    if dj_base != 0:
                        dj = direction * dj_base * scale
                        if dj > 0:
                            inertia_value = 1
                        elif dj < 0:
                            inertia_value = -1
                    if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + di, j + dj, inertia_value, use_moved_mat):
                        moved = True
                        break
                if moved:
                    continue
                
    for i in range(h - 1, -1, -1):
        for j in (range(w) if not reverse_flag else range(w - 1, -1, -1)):
            if field_water[i, j] and not field_moved[i, j]:
                found_water = True
                direction = int(field_inertia[i, j])
                if direction == 0:
                    if np.random.random() < 0.5:
                        direction = -1
                    else:
                        direction = 1
                    if not _cell_is_empty(field_ground, field_water, field_moved, field_inertia, h, w, i, j + direction):
                        direction = -direction

                moved = False
                for k in range(move_vectors.shape[0]):
                    di = int(move_vectors[k, 0])
                    dj_base = int(move_vectors[k, 1])
                    scale = int(move_vectors[k, 2])
                    dj = 0
                    inertia_value = 0
                    if dj_base != 0:
                        dj = direction * dj_base * scale
                        if dj > 0:
                            inertia_value = 1
                        elif dj < 0:
                            inertia_value = -1
                    if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + di, j + dj, inertia_value, use_moved_mat):
                        moved = True
                        break
                if moved:
                    continue
    return found_water


@njit(cache=True)
def simulate_ground(field_ground, field_water, erosion_value_down, erosion_value_side, erosion_value_diagonal):
    h, w = field_ground.shape
    for i in range(h):
        for j in range(w):
            if field_ground[i, j] > 0:
                if i - 1 >= 0 and field_water[i - 1, j]:
                    field_ground[i, j] -= erosion_value_down
                if j + 1 < w and field_water[i, j + 1]:
                    field_ground[i, j] -= erosion_value_side
                if j - 1 >= 0 and field_water[i, j - 1]:
                    field_ground[i, j] -= erosion_value_side
                if i - 1 >= 0 and j - 1 >= 0 and field_water[i - 1, j - 1]:
                    field_ground[i, j] -= erosion_value_diagonal
                if i - 1 >= 0 and j + 1 < w and field_water[i - 1, j + 1]:
                    field_ground[i, j] -= erosion_value_diagonal


def simulation_step(field_ground, field_water, field_moved, field_inertia, use_moved_mat, erosion_value_down, erosion_value_side, erosion_value_diagonal):
    simulate_ground(field_ground, field_water, erosion_value_down, erosion_value_side, erosion_value_diagonal)
    return simulate_water(field_ground, field_water, field_moved, field_inertia, MOVE_VECTORS, use_moved_mat)

def make_anim(field_ground, field_water, field_moved, field_inertia, steps, skip, interval):
    output_dir = Path(out_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_prefix = _next_run_prefix(output_dir)
    fields_to_color(color_field, field_ground, field_water, field_moved, field_inertia,
                    background_color, color_water, color_water_dark, color_ground_min,
                    color_ground_max, color_inertia_zero_light, color_inertia_zero_dark,
                    color_inertia_pos_light, color_inertia_pos_dark, color_inertia_neg_light,
                    color_inertia_neg_dark, ground_max, view_inertia, view_moved)

    fig = ax = im = None
    if view_enabled:
        plt.ion()
        fig, ax = plt.subplots()
        im = ax.imshow(color_field, animated=True)
        ax.set_axis_off()
        plt.show(block=False)
        plt.pause(max(interval, 1) / 1000)

    gif_path = output_dir / f"{run_prefix}.gif"
    mp4_path = output_dir / f"{run_prefix}.mp4"
    png_path = output_dir / f"{run_prefix}_final.png"
    frame_duration = max(interval, 1) / 1000
    video_writers = []
    with ExitStack() as stack:
        if save_gif:
            gif_writer = stack.enter_context(
                imageio.get_writer(gif_path, mode="I", duration=frame_duration, loop=0)
            )
            video_writers.append(gif_writer)
        if save_mp4:
            mp4_writer = stack.enter_context(
                imageio.get_writer(mp4_path, fps=fps, codec="libx264", quality=8)
            )
            video_writers.append(mp4_writer)

        final_frame = np.ascontiguousarray(color_field.copy())
        for writer in video_writers:
            writer.append_data(final_frame)
        water_exists = True
        for _ in range(steps):
            for _ in range(skip):
                water_exists = simulation_step(
                    field_ground,
                    field_water,
                    field_moved,
                    field_inertia,
                    use_moved_mat,
                    erosion_value_down,
                    erosion_value_side,
                    erosion_value_diagonal,
                )
                if not water_exists:
                    break
            fields_to_color(color_field, field_ground, field_water, field_moved, field_inertia,
                            background_color, color_water, color_water_dark, color_ground_min,
                            color_ground_max, color_inertia_zero_light, color_inertia_zero_dark,
                            color_inertia_pos_light, color_inertia_pos_dark, color_inertia_neg_light,
                            color_inertia_neg_dark, ground_max, view_inertia, view_moved)
            final_frame = np.ascontiguousarray(color_field.copy())
            for writer in video_writers:
                writer.append_data(final_frame)
            if view_enabled and im is not None:
                im.set_data(color_field)
                fig.canvas.draw_idle()
                fig.canvas.flush_events()
                plt.pause(0.001)
            if not water_exists:
                break

    imageio.imwrite(png_path, final_frame)
    if view_enabled and fig is not None:
        plt.pause(0.001)
        plt.ioff()
        plt.close(fig)
    return {"gif": gif_path if save_gif else None, "mp4": mp4_path if save_mp4 else None, "png": png_path}

if use_perlin_ground:
    fill_ground_perlin(field_ground, ground_level, ground_min, ground_max)
else:
    fill_ground(field_ground, (ground_min+ground_max)//2, ground_level)
# draw_circle(field_ground, (height*3//7, width//2), int(min(height, width)*0.4)//2, 1)
# draw_circle(field_ground, (height*3//7, width//2), int(min(height, width)*0.2)//2, 15)
draw_rectangle(field_water, (5, width//2), height//30, width//5, True)

make_anim(field_ground, field_water, field_moved, field_inertia, steps, skip, interval)