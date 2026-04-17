import numpy as np
from bcs import inflow

# ── Initial Particle Mass (Define this FIRST) ─────────────────────────────────
# A 2.0mm radius particle with a density of 1,000,000 mmol/m^3 holds ~12.56 million mmol C.
# If you change this mass, the starting radius (and the ocean box) will perfectly scale with it!
initial_poc_mass = 12566370.0  

# Calculate the initial radius dynamically from mass and density!
radius = float(np.sqrt((initial_poc_mass / inflow.poc_core) / np.pi))
# radius = 2.0  # HARDCODED TEST

# ── Domain (Scaled by initial radius) ─────────────────────────────────────────
# Lx and Ly are set ONCE based on the starting size, and stay static while the particle shrinks inside!
Lx = 20.0 * radius  
Ly = 10.0 * radius

Nx, Ny = int(331), int(287)

dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)
Total_Time = 10

# Particle Center
cx = 5.0 * radius   # Positioned 5 radii from the left wall
cy = Ly / 2.0       # perfectly centered vertically

# ── Target Dimensionless Numbers ──────────────────────────────────────────────
Re_target = 1   # Reynolds number
Sc_target = 660   # Schmidt number

# Pe = Re * Sc
Pe_calc = Re_target * Sc_target  

# ── Derived Physics Parameters ────────────────────────────────────────────────
U_bg = 6.0  

# Calculate required Kinematic Viscosity
# Formula: Re = (U * radius) / nu  --->  nu = (U * radius) / Re
nu = (U_bg * radius) / Re_target

# Calculate required Scalar Diffusivity (K)
# Formula: Sc = nu / K        --->  K = nu / Sc
K = nu / Sc_target

# Sherwood number
Sh = 1 + 0.619 * Re_target * 0.412 * Sc_target**(1/3)

print(f"\n── Simulation Physics ──")
print(f"Targets  | Re: {Re_target}  |  Sc: {Sc_target}  |  Pe: {Pe_calc}")
print(f"Derived  | Sh: {Sh:.2f}  |  nu: {nu:.2f} |  K:  {K:.4f}")
print(f"────────────────────────\n")

# ── Time Stepping ─────────────────────────────────────────────────────────────
target_CFL = 0.2


# ── Steady State Optimization ─────────────────────────────────────────────────
freeze_flow = True         # Toggle on or off
flow_tolerance = 4e-4      # The threshold for steady state 
min_flow_steps = 100