#!/usr/bin/env python
# coding: utf-8

# In[2]:


import numpy as np 
from matplotlib import pyplot as plt


# In[55]:


def acceleration(position):
    r = np.linalg.norm(position)
    accel = -mu * position / r**3 
    return accel

def swept_area(points):
    x, y = points[:, 0], points[:, 1]
    area = 1/2 * np.sum((x[:-1]*y[1:]) - (x[1:]*y[:-1]))
    return area

def kepler(dt, a, e):
    r_perihelion = a * (1 - e)
    v_perihelion = np.sqrt(mu / a * ((1 + e) / (1 - e)))

    pos = np.array([r_perihelion, 0.0])
    vel = np.array([0.0, v_perihelion])

    position_list, time_list = [], []

    period = 2 * np.pi * np.sqrt(a**3/mu)
    step = int(period/dt)

    for i in range(step + 1):
        position_list.append(pos.copy())
        time_list.append(i * dt)
        a_orb = acceleration(pos)
        pos += vel * dt + 1/2 * a_orb * dt**2
        vel += (a_orb + acceleration(pos)) / 2 * dt

    positions = np.array(position_list)
    times = np.array(time_list)

    n = len(positions)
    m = n // 3
    A1 = swept_area(positions[:m])
    A2 = swept_area(positions[m:2*m])
    A3 = swept_area(positions[2*m:])
    three_area = [A1, A2, A3]

    return positions, times, three_area, m

def make_wedge(arc_points):
    return np.vstack(([0, 0], arc_points, [0, 0]))

# First and Second law
mu = 39.477
dt = 0.001
e = 0.0167

a_single = 1.0
final_position, final_time, area, m = kepler(dt, a_single, e)

fig1, ax1 = plt.subplots(figsize=(8, 8))

ax1.plot(final_position[:, 0], final_position[:, 1], 'k')
ax1.plot(0, 0, 'yo', ms=15, label='Sun')
ax1.plot(final_position[0, 0], final_position[0, 1], 'ro', ms=6, label='Earth')

wedge1 = make_wedge(final_position[:m])
ax1.fill(wedge1[:, 0], wedge1[:, 1], facecolor='none', edgecolor='red', linestyle='--', alpha=1.0)
ax1.fill(wedge1[:, 0], wedge1[:, 1], facecolor='none', edgecolor='red', hatch='//', alpha=0.8, label=f'Area 1: {area[0]:.4f}')

wedge2 = make_wedge(final_position[m:2*m])
ax1.fill(wedge2[:, 0], wedge2[:, 1], facecolor='none', edgecolor='blue', linestyle='--', alpha=1.0)
ax1.fill(wedge2[:, 0], wedge2[:, 1], facecolor='none', edgecolor='green', hatch='\\\\', alpha=0.8, label=f'Area 2: {area[1]:.4f}')

wedge3 = make_wedge(final_position[2*m:])
ax1.fill(wedge3[:, 0], wedge3[:, 1], facecolor='none', edgecolor='green', linestyle='--', alpha=1.0)
ax1.fill(wedge3[:, 0], wedge3[:, 1], facecolor='none', edgecolor='blue', hatch='||', alpha=0.8, label=f'Area 3: {area[2]:.4f}')

ax1.set_aspect('equal')
ax1.set_xlabel('x (AU)', fontsize=12)
ax1.set_ylabel('y (AU)', fontsize=12)
ax1.set_title("Kepler's Second Law")
ax1.grid()
ax1.legend()
plt.tight_layout()
plt.show()

print(f'Final time: {final_time[-1]:.3f} years')
print()

# Third Law
a_list = [0.5, 1.0, 2.0, 3.0]

data_times = []
for a in a_list:
    _,time_list,_,_ = kepler(dt, a, e)
    data_times.append(time_list[-1])

print(f'''Period of each differents semi-major axis are
a = {a_list[0]} AU; T = {data_times[0]} Year
a = {a_list[1]} AU; T = {data_times[1]} Year
a = {a_list[2]} AU; T = {data_times[2]} Year
a = {a_list[3]} AU; T = {data_times[3]} Year
''')

a_cube = [a**3 for a in a_list]
T_square = [T**2 for T in data_times]

plt.plot(a_cube, T_square)
for i in range (len(a_list)):
    plt.plot(a_cube[i], T_square[i], 'bo')
plt.title("Kepler's Third Law")
plt.xlabel('a^3 (AU^3)')
plt.ylabel('T^2 (Year^2)')
plt.grid()
plt.show()


# In[ ]:




