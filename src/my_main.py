from __future__ import annotations

import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
import numpy as np
from numba import njit
# import cv2


height, width = 500, 700
steps = 10000
skip = 1
field_ground = np.zeros((height, width), dtype=np.int16)
field_water = np.zeros((height, width), dtype=np.bool)
field_moved = np.zeros_like(field_water)
field_inertia = np.zeros((height, width), dtype=np.int8)
color_field = np.zeros((height, width, 3), dtype=np.uint8)
ground_level = int(width*0.1)
ground_min = 1
ground_max = 100
out_dir = "out_my"
background_color = np.array([255, 255, 255], dtype=np.uint8)
color_water = np.array([0, 0, 128], dtype=np.uint8)
color_water_dark = np.array([0, 0, 64], dtype=np.uint8)
color_ground_min = np.array([200, 128, 128], dtype=np.uint8)
color_ground_max = np.array([100, 70, 70], dtype=np.uint8)
view_inertia = True
view_moved = True
color_inertia_zero_light = np.array([255, 255, 150], dtype=np.uint8)
color_inertia_zero_dark = np.array([170, 170, 40], dtype=np.uint8)
color_inertia_pos_light = np.array([255, 200, 120], dtype=np.uint8)
color_inertia_pos_dark = np.array([180, 100, 20], dtype=np.uint8)
color_inertia_neg_light = np.array([140, 255, 160], dtype=np.uint8)
color_inertia_neg_dark = np.array([0, 128, 0], dtype=np.uint8)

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


@njit(cache=True)
def fields_to_color(
    color_field,
    field_ground,
    field_water,
    field_moved,
    field_inertia,
    background_color,
    color_water_light,
    color_water_dark,
    color_ground_min,
    color_ground_max,
    color_inertia_zero_light,
    color_inertia_zero_dark,
    color_inertia_pos_light,
    color_inertia_pos_dark,
    color_inertia_neg_light,
    color_inertia_neg_dark,
    ground_max,
    view_inertia,
    view_moved,
):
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
def _try_move(field_ground, field_water, field_moved, field_inertia, h, w, src_i, src_j, dst_i, dst_j, inertia_value):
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
    if field_moved[src_i, src_j]:
        return False
    return True

@njit(cache=True)
def simulate_water(field_ground, field_water, field_moved, field_inertia):
    h, w = field_ground.shape

    for i in range(h):
        for j in range(w):
            field_moved[i, j] = False
    reverse_flag = np.random.random() < 0.5
    for i in range(h - 1, -1, -1):
        for j in (range(w) if reverse_flag else range(w - 1, -1, -1)):
            if field_water[i, j] and not field_moved[i, j]:
                
                direction = field_inertia[i, j]
                if direction == 0:
                    if np.random.random() < 0.5:
                        direction = -1
                    else:
                        direction = 1
                    if not _cell_is_empty(field_ground, field_water, field_moved, field_inertia, h, w, i, j+direction):
                        direction *= -1
                        
                
            
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j, 0):
                #     continue
                
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction, direction):
                #     continue
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction, -direction):
                #     continue

                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction, direction):
                #     continue
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction, -direction):
                #     continue
                

                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j, 0):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j, 0):
                    continue


                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction, -direction):
                    continue


                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction*2, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction*2, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction*2, -direction):
                    continue
                
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction*3, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction*3, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction*3, -direction):
                    continue
                
        
    for i in range(h - 1, -1, -1):
        for j in (range(w) if not reverse_flag else range(w - 1, -1, -1)):
            if field_water[i, j] and not field_moved[i, j]:
                
                direction = field_inertia[i, j]
                if direction == 0:
                    if np.random.random() < 0.5:
                        direction = -1
                    else:
                        direction = 1
                    if not _cell_is_empty(field_ground, field_water, field_moved, field_inertia, h, w, i, j+direction):
                        direction *= -1
                        
                
            
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j, 0):
                #     continue
                
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction, direction):
                #     continue
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction, -direction):
                #     continue

                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction, direction):
                #     continue
                # if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction, -direction):
                #     continue
                

                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j, 0):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j, 0):
                    continue


                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction, -direction):
                    continue


                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction*2, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction*2, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction*2, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction*2, -direction):
                    continue
                
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 2, j - direction*3, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i + 1, j - direction*3, -direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j + direction*3, direction):
                    continue
                if _try_move(field_ground, field_water, field_moved, field_inertia, h, w, i, j, i, j - direction*3, -direction):
                    continue
                


def simulate_ground(field_ground, field_water):
    pass

def simulation_step(field_ground, field_water, field_moved, field_inertia):
    simulate_ground(field_ground, field_water)
    simulate_water(field_ground, field_water, field_moved, field_inertia)

def make_anim(field_ground, field_water, field_moved, field_inertia, steps, skip):
    fig, ax = plt.subplots()
    fields_to_color(
        color_field,
        field_ground,
        field_water,
        field_moved,
        field_inertia,
        background_color,
        color_water,
        color_water_dark,
        color_ground_min,
        color_ground_max,
        color_inertia_zero_light,
        color_inertia_zero_dark,
        color_inertia_pos_light,
        color_inertia_pos_dark,
        color_inertia_neg_light,
        color_inertia_neg_dark,
        ground_max,
        view_inertia,
        view_moved,
    )
    im = ax.imshow(color_field, animated=True)
    ax.set_axis_off()

    def update(_):
        for i in range(skip):
            simulation_step(field_ground, field_water, field_moved, field_inertia)
        fields_to_color(
            color_field,
            field_ground,
            field_water,
            field_moved,
            field_inertia,
            background_color,
            color_water,
            color_water_dark,
            color_ground_min,
            color_ground_max,
            color_inertia_zero_light,
            color_inertia_zero_dark,
            color_inertia_pos_light,
            color_inertia_pos_dark,
            color_inertia_neg_light,
            color_inertia_neg_dark,
            ground_max,
            view_inertia,
            view_moved,
        )
        im.set_data(color_field)
        return (im,)

    anim = FuncAnimation(
        fig,
        update,
        frames=steps,
        interval=50,  # 20 FPS
        blit=True,
        repeat=False,
    )
    plt.show()
    return anim

fill_ground(field_ground, (ground_min+ground_max)//2, ground_level)
draw_circle(field_ground, (height//2, width//2), int(min(height, width)*0.8)//2, 0)
draw_rectangle(field_water, (5, width//2), height//6, width, True)

make_anim(field_ground, field_water, field_moved, field_inertia, steps, skip)