# plotting.py
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from matplotlib.patches import Circle

def generate_plots(c_snapshots, n2o_snapshots, no3_snapshots, no2_snapshots, n2_snapshots, doc_snapshots, nh4_snapshots, w_snapshots, u_snapshots, v_snapshots, p_snapshots, snapshot_times, cfg):
    x = np.linspace(0, cfg.Lx, cfg.Nx)
    y = np.linspace(0, cfg.Ly, cfg.Ny)
    X, Y = np.meshgrid(x, y, indexing='ij')

    # ── 2D Animation (4 rows, 2 columns) ──────────────────────────────────────────
    plt.rcParams['animation.embed_limit'] = 250
    
    # Create a figure with 4 rows and 2 columns (keeping figsize 10x10 as requested)
    fig, axes = plt.subplots(4, 2, figsize=(12, 12), sharex=True, sharey=True)
    
    # Flatten the 2D array of axes for easy iteration and unpacking
    axes_flat = axes.flatten()
    ax_vel, ax_o2, ax_no3, ax_no2, ax_n2o, ax_n2, ax_doc, ax_nh4 = axes_flat

    # Apply standard domain styling to all 8 subplots
    for ax in axes_flat:
        ax.set_xlim(0, cfg.Lx)
        ax.set_ylim(0, cfg.Ly)
        circle = Circle((cfg.cx, cfg.cy), cfg.radius, color='white', fill=False, linewidth=2)
        ax.add_patch(circle)
        ax.axhline(cfg.cy, color='black', linestyle='--', alpha=0.6)
        ax.axvline(cfg.cx, color='black', linestyle='--', alpha=0.6)

    skip = 8

    # 1. Velocity Plot
    speed = np.sqrt(u_snapshots[0]**2 + v_snapshots[0]**2)
    im_vel = ax_vel.imshow(speed.T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='jet', vmin=0, vmax=cfg.U_bg * 3)
    plt.colorbar(im_vel, ax=ax_vel, label='Speed (mm/s)')
    Q = ax_vel.quiver(X[::skip, ::skip], Y[::skip, ::skip],
                      u_snapshots[0][::skip, ::skip], v_snapshots[0][::skip, ::skip],
                      color='white', scale=cfg.U_bg * 70, alpha=0.8)
    ax_vel.set_title("Velocity", fontweight='bold')

    # 2. O2 Plot
    im_o2 = ax_o2.imshow(c_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=0, vmax=1.0)
    plt.colorbar(im_o2, ax=ax_o2, label='O2 Concentration')
    ax_o2.set_title("O2", fontweight='bold')

    # 3. NO3 Plot (Assuming max is ~30 based on inflow)
    im_no3 = ax_no3.imshow(no3_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=10, vmax=30.0)
    plt.colorbar(im_no3, ax=ax_no3, label='NO3 Concentration')
    ax_no3.set_title("NO3", fontweight='bold')

    # 4. NO2 Plot (Dynamically scale max value based on the final frame)
    no2_vmax = max(0.01, np.max(no2_snapshots[-1])) 
    im_no2 = ax_no2.imshow(no2_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=0, vmax=no2_vmax)
    plt.colorbar(im_no2, ax=ax_no2, label='NO2 Concentration')
    ax_no2.set_title("NO2", fontweight='bold')

    # 5. N2O Plot (Dynamically scale max value based on the final frame)
    n2o_vmax = max(0.01, np.max(n2o_snapshots[-1])) 
    im_n2o = ax_n2o.imshow(n2o_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=0, vmax=n2o_vmax)
    plt.colorbar(im_n2o, ax=ax_n2o, label='N2O Concentration')
    ax_n2o.set_title("N2O", fontweight='bold')

    # 6. N2 Plot (Dynamically scale max value based on the final frame)
    n2_vmax = max(0.01, np.max(n2_snapshots[-1])) 
    im_n2 = ax_n2.imshow(n2_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=0, vmax=n2_vmax)
    plt.colorbar(im_n2, ax=ax_n2, label='N2 Concentration')
    ax_n2.set_title("N2", fontweight='bold')

    # 7. DOC Plot (Using frame 0 for max, as DOC starts high and depletes)
    doc_vmax = max(0.1, np.max(doc_snapshots[0]))
    im_doc = ax_doc.imshow(doc_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='YlGn', vmin=5, vmax=doc_vmax*0.85)
    plt.colorbar(im_doc, ax=ax_doc, label='DOC Concentration')
    ax_doc.set_title("DOC", fontweight='bold')

    # 8. NH4 Plot (Dynamically scale max value based on the final frame)
    nh4_vmax = max(0.01, np.max(nh4_snapshots[-1]))
    im_nh4 = ax_nh4.imshow(nh4_snapshots[0].T, origin='lower', extent=[0, cfg.Lx, 0, cfg.Ly], cmap='plasma', vmin=0, vmax=nh4_vmax)
    plt.colorbar(im_nh4, ax=ax_nh4, label='NH4 Concentration')
    ax_nh4.set_title("NH4", fontweight='bold')

    # Add particle scatter plots to all 8 axes
    # p_plots = [ax.plot(p_snapshots[0][0], p_snapshots[0][1], 'ko', markersize=2, alpha=0.5)[0] for ax in axes_flat]

    # Global Title
    global_title = fig.suptitle("Time: 0.00", fontsize=16, fontweight='bold')
    plt.tight_layout(rect=[0, 0.03, 1, 0.96]) # Prevent overlap with suptitle

    def update(frame_idx):
        # Update Velocity
        speed = np.sqrt(u_snapshots[frame_idx]**2 + v_snapshots[frame_idx]**2)
        im_vel.set_data(speed.T)
        Q.set_UVC(u_snapshots[frame_idx][::skip, ::skip], v_snapshots[frame_idx][::skip, ::skip])

        # Update Biogeochem
        im_o2.set_data(c_snapshots[frame_idx].T)
        im_no3.set_data(no3_snapshots[frame_idx].T)
        im_no2.set_data(no2_snapshots[frame_idx].T)
        im_n2o.set_data(n2o_snapshots[frame_idx].T)
        im_n2.set_data(n2_snapshots[frame_idx].T)
        im_doc.set_data(doc_snapshots[frame_idx].T)
        im_nh4.set_data(nh4_snapshots[frame_idx].T)

        # Update Particles
        # for p_plot in p_plots:
        #     p_plot.set_data(p_snapshots[frame_idx][0], p_snapshots[frame_idx][1])

        global_title.set_text(f"Time: {snapshot_times[frame_idx]:.2f}")
        
        return [im_vel, Q, im_o2, im_no3, im_no2, im_n2o, im_n2, im_doc, im_nh4] # + p_plots

    anim = animation.FuncAnimation(fig, update, frames=len(c_snapshots), interval=0.3, blit=False)
    anim.save('low_visc_high_diffusion.mp4', writer='ffmpeg', fps=60)
    print("Saved main_sim.mp4")
    plt.show()

    #############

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