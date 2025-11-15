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
# import cv2


height, width = 100, 150
steps = 10
field_ground = np.zeros((height, width), dtype=np.int16)
field_water = np.zeros((height, width), dtype=np.bool)
field_moved = np.zeros_like(field_water)
color_field = np.zeros((height, width, 3), dtype=np.uint8)
ground_level = int(width*0.1)
ground_min = 1
ground_max = 100
out_dir = "out_my"
background_color = np.array([255, 255, 255], dtype=np.uint8)
color_water = np.array([0, 0, 128], dtype=np.uint8)
color_ground_min = np.array([200, 128, 128], dtype=np.uint8)
color_ground_max = np.array([100, 70, 70], dtype=np.uint8)

def draw_circle(field, center, rad, value):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if (i - center[0])**2 + (j - center[1])**2 <= rad**2:
                field[i, j] = value

def draw_rectangle(field, center, height, width, value):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if i > center[0] - height//2 and i < center[0] + height//2 and j > center[1] - width//2 and j < center[1] + width//2:
                field[i, j] = value

def fill_ground(field, value, ground_level):
    for i in range(field.shape[0]):
        for j in range(field.shape[1]):
            if i > ground_level:
                field[i,j] = value


def fields_to_color(color_field, field_ground, field_water, background_color, color_water, color_ground_min, color_ground_max, ground_max):
    # ground color shold be gradient from min to max
    for i in range(color_field.shape[0]):
        for j in range(color_field.shape[1]):
            color_field[i, j, :] = background_color
            if field_ground[i, j]>0:
                gamma = field_ground[i,j]/ground_max
                color_field[i, j, :] = (color_ground_min*(1-gamma) + color_ground_max*gamma).astype(np.uint8)
            if field_water[i, j]:
                color_field[i, j, :] = color_water

# plt.imshow(color_field)
# plt.show()
# fields_to_color(color_field, field_ground, field_water, background_color, color_water, color_ground_min, color_ground_max, ground_max)
# plt.imshow(field_ground)
# plt.show()
# plt.imshow(field_water)
# plt.show()
# plt.imshow(color_field)
# plt.show()


def simulate_water(field_ground, field_water, field_moved):
    field_moved.fill(False)
    h, w = field_ground.shape
    def cell_empty(i, j):
        return i >= 0 and i < h and j >=0 and j < w and field_ground[i,j]<=0 and not field_water
    def move_water(i, j, i_, j_):
        field_water[i_,j_]=True
        field_water[i,j]=False
        field_moved[i_,j_]=True
        print(f"water moved from {i,j} to {i_,j_}")
    def check_move(i, j, i_, j_):
        res = cell_empty(i_,j_)
        if res:
            move_water(i,j,i_,j_)
        return res
    for i in range(0, h, -1):
        for j in range(w):
            if field_water[i,j] and not field_moved[i,j]:
                if check_move(i, j, i+1, j):
                    pass
                elif check_move(i, j, i+1, j+1):
                    pass
                elif check_move(i, j, i+1, j-1):
                    pass
                elif check_move(i, j, i, j+1):
                    pass
                elif check_move(i, j, i, j-1):
                    pass
    pass

def simulate_ground(field_ground, field_water):
    pass

def simulation_step(field_ground, field_water, field_moved):
    simulate_ground(field_ground, field_water)
    simulate_water(field_ground, field_water, field_moved)

def make_anim(field_ground, field_water, field_moved, steps):
    fig, ax = plt.subplots()
    fields_to_color(color_field, field_ground, field_water, background_color, color_water, color_ground_min, color_ground_max, ground_max)
    im = ax.imshow(color_field, animated=True)
    ax.set_axis_off()

    def update(_):
        simulation_step(field_ground, field_water, field_moved)
        print("new_step")
        fields_to_color(color_field, field_ground, field_water, background_color, color_water, color_ground_min, color_ground_max, ground_max)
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
draw_rectangle(field_water, (5, width//2), 5, 50, True)

make_anim(field_ground, field_water, field_moved, steps)