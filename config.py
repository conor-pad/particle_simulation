# ── Domain & Plotting ─────────────────────────────────────────────────────────
PLOT_MODE = "velocity"  # Options: "o2", "vorticity", "velocity"

Lx, Ly = 40.0, 12.5
# Nx, Ny = 215, 145
Nx, Ny = 125, 75

dx = Lx / (Nx - 1)
dy = Ly / (Ny - 1)
Total_Time = 25

# ── Physics Parameters ────────────────────────────────────────────────────────
Sc        = 500
nu        = 1e-6
K         = 0.1025
U_bg      = 10.0
R         = 0.05
R_denit   = 2.0
O2_thresh = 0.04

# ── Particle Parameters ───────────────────────────────────────────────────────
cx, cy = 10.0, Ly / 2.0
radius = 2.5

# ── Time Stepping ─────────────────────────────────────────────────────────────
target_CFL = 0.2