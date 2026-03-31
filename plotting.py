# plotting.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle

def generate_plots(c_snapshots, n2o_snapshots, w_snapshots, u_snapshots, v_snapshots, p_snapshots, snapshot_times, cfg):
    x = np.linspace(0, cfg.Lx, cfg.Nx)
    y = np.linspace(0, cfg.Ly, cfg.Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # ── 2D Animation ──────────────────────────────────────────────────────────────
    plt.rcParams['animation.embed_limit'] = 250
    fig, ax = plt.subplots(figsize=(14, 5.5))
    ax.set_xlim(0, cfg.Lx); ax.set_ylim(0, cfg.Ly)

    skip = 8
    Q    = None

    if cfg.PLOT_MODE == "o2":
        c_plot = ax.imshow(c_snapshots[0].T, origin='lower',
                           extent=[0, cfg.Lx, 0, cfg.Ly], cmap='rainbow', vmin=0, vmax=1.0)
        plt.colorbar(c_plot, label='O2 Concentration')
    elif cfg.PLOT_MODE == "vorticity":
        vmax = np.max(np.abs(w_snapshots[-1])) * 0.5
        if vmax == 0: vmax = 0.1
        c_plot = ax.imshow(w_snapshots[0].T, origin='lower',
                           extent=[0, cfg.Lx, 0, cfg.Ly], cmap='RdBu_r', vmin=-vmax, vmax=vmax)
        plt.colorbar(c_plot, label='Vorticity (1/s)')
    elif cfg.PLOT_MODE == "velocity":
        speed  = np.sqrt(u_snapshots[0]**2 + v_snapshots[0]**2)
        c_plot = ax.imshow(speed.T, origin='lower',
                           extent=[0, cfg.Lx, 0, cfg.Ly], cmap='jet', vmin=0, vmax=cfg.U_bg * 3)
        plt.colorbar(c_plot, label='Speed (mm/s)')
        Q = ax.quiver(X[::skip, ::skip], Y[::skip, ::skip],
                      u_snapshots[0][::skip, ::skip], v_snapshots[0][::skip, ::skip],
                      color='white', scale=cfg.U_bg * 70, alpha=0.8)

    p_plot, = ax.plot(p_snapshots[0][0], p_snapshots[0][1], 'ko', markersize=2, alpha=0.5)

    circle = Circle((cfg.cx, cfg.cy), cfg.radius, color='white', fill=False, linewidth=2)
    ax.add_patch(circle)
    ax.axhline(cfg.cy, color='black', linestyle='--', alpha=0.6)
    ax.axvline(cfg.cx, color='black', linestyle='--', alpha=0.6)
    ax.plot(cfg.cx - (cfg.radius / 2.0), cfg.cy, 'go', markersize=6, markeredgecolor='white', label='Left')
    ax.plot(cfg.cx,                   cfg.cy, 'ro', markersize=6, markeredgecolor='white', label='Center')
    ax.plot(cfg.cx + (cfg.radius / 2.0), cfg.cy, 'bo', markersize=6, markeredgecolor='white', label='Right')
    title = ax.set_title("Time: 0.00")
    ax.legend(loc='upper right')
    # plt.close()

    def update(frame_idx):
        if cfg.PLOT_MODE == "o2":
            c_plot.set_data(c_snapshots[frame_idx].T)
        elif cfg.PLOT_MODE == "vorticity":
            c_plot.set_data(w_snapshots[frame_idx].T)
        elif cfg.PLOT_MODE == "velocity":
            speed = np.sqrt(u_snapshots[frame_idx]**2 + v_snapshots[frame_idx]**2)
            c_plot.set_data(speed.T)
            Q.set_UVC(u_snapshots[frame_idx][::skip, ::skip],
                      v_snapshots[frame_idx][::skip, ::skip])
        p_plot.set_data(p_snapshots[frame_idx][0], p_snapshots[frame_idx][1])
        title.set_text(f"Time: {snapshot_times[frame_idx]:.2f}")
        if cfg.PLOT_MODE == "velocity":
            return c_plot, Q, p_plot, title
        return c_plot, p_plot, title

    anim = animation.FuncAnimation(fig, update, frames=len(c_snapshots),
                                    interval=15, blit=False)
    # anim.save('main_sim.mp4', writer='ffmpeg', fps=60)
    # print("Saved main_sim.mp4")
    plt.show()

    # ── 1D Cross-Section Animation ────────────────────────────────────────────────
    y_slice = cfg.cy;  idx_y = int(y_slice / cfg.dy)
    x_slice = cfg.cx;  idx_x = int(x_slice / cfg.dx)

    fig_1d, (ax_h, ax_v) = plt.subplots(1, 2, figsize=(14, 4))
    line_h,     = ax_h.plot(x, c_snapshots[0][:, idx_y],   'b-',  lw=2, label='O2')
    line_h_n2o, = ax_h.plot(x, n2o_snapshots[0][:, idx_y], 'm--', lw=2, label='N2O')
    ax_h.axvline(cfg.cx - cfg.radius, color='k', linestyle='--', alpha=0.5, label='Particle Bound')
    ax_h.axvline(cfg.cx + cfg.radius, color='k', linestyle='--', alpha=0.5)
    ax_h.set_title("Horizontal Slice"); ax_h.set_xlabel("X coordinate")
    ax_h.set_ylabel("Concentration")
    ax_h.set_ylim(-0.1, 1.1); ax_h.set_xlim(0, cfg.Lx)
    ax_h.grid(True, linestyle='--', alpha=0.6); ax_h.legend(loc='upper right')

    line_v,     = ax_v.plot(y, c_snapshots[0][idx_x, :],   'r-',  lw=2, label='O2')
    line_v_n2o, = ax_v.plot(y, n2o_snapshots[0][idx_x, :], 'm--', lw=2, label='N2O')
    ax_v.axvline(cfg.cy - cfg.radius, color='k', linestyle='--', alpha=0.5, label='Particle Bound')
    ax_v.axvline(cfg.cy + cfg.radius, color='k', linestyle='--', alpha=0.5)
    ax_v.set_title("Vertical Slice"); ax_v.set_xlabel("Y coordinate")
    ax_v.set_ylabel("Concentration")
    ax_v.set_ylim(-0.1, 1.1); ax_v.set_xlim(0, cfg.Ly)
    ax_v.grid(True, linestyle='--', alpha=0.6); ax_v.legend(loc='upper right')
    plt.tight_layout(); plt.close()

    def update_1d(frame_idx):
        line_h.set_ydata(c_snapshots[frame_idx][:, idx_y])
        line_h_n2o.set_ydata(n2o_snapshots[frame_idx][:, idx_y])
        line_v.set_ydata(c_snapshots[frame_idx][idx_x, :])
        line_v_n2o.set_ydata(n2o_snapshots[frame_idx][idx_x, :])
        fig_1d.suptitle(f"Time: {snapshot_times[frame_idx]:.2f}", fontsize=14)
        return line_h, line_h_n2o, line_v, line_v_n2o

    # anim_1d = animation.FuncAnimation(fig_1d, update_1d, frames=len(c_snapshots), interval=100, blit=False)
    # anim_1d.save('1D_Cross_Sections.mp4', writer='ffmpeg', fps=50)
    # print("Saved 1D_Cross_Sections.mp4")
    

    # ── Time-Series Plot ──────────────────────────────────────────────────────────
    x_left, x_center, x_right = cfg.cx - (cfg.radius / 2.0), cfg.cx, cfg.cx + (cfg.radius / 2.0)
    idx_y        = int(cfg.cy / cfg.dy)
    idx_x_left   = int(x_left   / cfg.dx)
    idx_x_center = int(x_center / cfg.dx)
    idx_x_right  = int(x_right  / cfg.dx)

    o2_left    = [snap[idx_x_left,   idx_y] for snap in c_snapshots]
    o2_center  = [snap[idx_x_center, idx_y] for snap in c_snapshots]
    o2_right   = [snap[idx_x_right,  idx_y] for snap in c_snapshots]
    n2o_left   = [snap[idx_x_left,   idx_y] for snap in n2o_snapshots]
    n2o_center = [snap[idx_x_center, idx_y] for snap in n2o_snapshots]
    n2o_right  = [snap[idx_x_right,  idx_y] for snap in n2o_snapshots]

    fig_time, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
    fig_time.text(0.04, 0.5, 'O2 Concentration',  va='center', rotation='vertical',
                  fontsize=12, fontweight='bold', color='blue')
    fig_time.text(0.96, 0.5, 'N2O Concentration', va='center', rotation='vertical',
                  fontsize=12, fontweight='bold', color='magenta')

    for ax, o2_dat, n2o_dat, loc_title, color in zip(
            [ax1, ax2, ax3],
            [o2_left, o2_center, o2_right],
            [n2o_left, n2o_center, n2o_right],
            ["Left", "Center", "Right"],
            ['green', 'red', 'blue']):
        ax.plot(snapshot_times, o2_dat, '-', color=color, lw=2.5, label='O2 (Solid)')
        ax.set_title(f"{loc_title} Point (at x={x_left:.3f})", color=color,
                     fontweight='bold', fontsize=12)
        ax.set_xlabel("Time (s)")
        ax.set_ylim((0.0, 1.1))
        ax.set_xlim((0, cfg.Total_Time))
        ax.grid(True, linestyle='--', alpha=0.5)
        
        ax_n2o = ax.twinx()
        ax_n2o.plot(snapshot_times, n2o_dat, '--', color=color, lw=2.5, label='N2O (Dashed)')
        ax_n2o.set_ylim((0.0, 25.0))
        
        if ax == ax3:
            lines, labels   = ax.get_legend_handles_labels()
            lines2, labels2 = ax_n2o.get_legend_handles_labels()
            ax_n2o.legend(lines + lines2, labels + labels2, loc='center right', fontsize=10)

    plt.suptitle("Coupled O2 and N2O Dynamics inside the Sinking Particle",
                 fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0.05, 0, 0.95, 0.95])
    
    # Uncomment if you want to save the final graph png
    # fig_time.savefig('O2_N2O_Final_TimeSeries.png', dpi=300, bbox_inches='tight')
    # print("Saved O2_N2O_Final_TimeSeries.png")