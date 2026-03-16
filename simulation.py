import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

hbar = 1
m = 1

Nx = 800
x = np.linspace(-100, 100, Nx)
dx = x[1] - x[0]
dt = 0.05

V = np.zeros(Nx)
V[(x > -5) & (x < 5)] = 1.0

x0 = -40
k0 = 2.0
sigma = 5

psi = np.exp(-(x - x0)**2/(2*sigma**2)) * np.exp(1j*k0*x)
psi /= np.sqrt(np.sum(np.abs(psi)**2))

# Construct matrices for Crank-Nicolson
alpha = 1j*hbar*dt/(2*m*dx**2)

main_diag = np.ones(Nx) + 1j*dt*V/2 + 2*alpha
off_diag = -alpha * np.ones(Nx-1)

A = np.diag(main_diag) + np.diag(off_diag,1) + np.diag(off_diag,-1)

main_diag_B = np.ones(Nx) - 1j*dt*V/2 - 2*alpha
B = np.diag(main_diag_B) - np.diag(off_diag,1) - np.diag(off_diag,-1)

# Plot
fig, ax = plt.subplots()
line, = ax.plot(x, np.abs(psi)**2)
ax.set_ylim(0, 0.2)

def update(frame):
    global psi
    psi = np.linalg.solve(A, B @ psi)
    line.set_ydata(np.abs(psi)**2)
    return line,

ani = FuncAnimation(fig, update, frames=600, interval=30)
plt.show()
