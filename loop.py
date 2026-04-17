# loop.py
import torch
import numpy as np
import time as _time
from tqdm import tqdm
from alive_progress import alive_bar

from bcs import apply_bcs
from physics import get_psi_pert, get_rhs_batched, update_particle_mask

def run_simulation(state, cfg, device, mask_update_interval=10):
    """
    mask_update_interval: how many timesteps between particle mask rebuilds.
    Rebuilding every step is accurate but costs ~1ms/step on CPU for the numpy ops.
    Every 10 steps is a good balance — the particle shrinks slowly enough that
    the mask lag is sub-grid-cell per interval.
    """
    dt = state['dt']
    w = state['w']
    tracers = state['tracers'] 
    psi_bg = state['psi_bg']
    u_full = state['u_full']
    v_full = state['v_full']
    tracer_names = state['tracer_names']

# We only save O2 and N2O to keep memory usage low and because plotting.py expects them
    w_snapshots, c_snapshots, n2o_snapshots, no3_snapshots, no2_snapshots, n2_snapshots, nh4_snapshots, doc_snapshots, poc_snapshots = [], [], [], [], [], [], [], [], []
    u_snapshots, v_snapshots = [], []
    snapshot_times = []

    n_steps = int(cfg.Total_Time / dt)
    snapshot_interval = max(1, int(0.015 / dt))

    print(f"Total steps: {n_steps}  |  Snapshot every {snapshot_interval} steps")
    print("Starting 8-Tracer SSP-RK3 Loop on M2 GPU.", flush=True)
    _loop_start = _time.perf_counter()

    # ── Main Loop ────────────────────────────────────────────────────────────
    for n in tqdm(range(n_steps),
                  desc="Simulating..",
                  ascii="⡀⡄⡆⡇▞▚░▒▓",
                  unit="steps",
                  bar_format='{desc}: {percentage:3.0f}%|{bar:50}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):

    # with alive_bar(n_steps, title="Simulating..", bar="smooth", spinner="waves", length=40) as bar:
    
        # for n in range(n_steps): # remove if using tqdm, indent everything back 1.

        current_time = n * dt

        # ── Dynamic Particle Shrink ───────────────────────────────────────────
        # Recompute drag_mask / particle_mask from current POC mass every N steps.
        # This is what makes the obstacle physically shrink as POC is consumed.
        if n % mask_update_interval == 0:
            update_particle_mask(state, cfg, device)

        pm = state['particle_mask']   # shorthand — already on GPU

        # ── STAGE 1 ──────────────────────────────────────────────────────────
        psi_pert = get_psi_pert(w, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_tracers = get_rhs_batched(w, tracers, psi_tot, state, cfg)
        
        # Dictionary comprehension to apply Euler step to all tracers instantly
        w1_temp = w + dt * rhs_w
        t1_temp = {name: tracers[name] + dt * rhs_tracers[name] for name in tracer_names}
        w1, t1  = apply_bcs(w1_temp, t1_temp, particle_mask=pm)

        # ── STAGE 2 ──────────────────────────────────────────────────────────
        psi_pert = get_psi_pert(w1, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_tracers = get_rhs_batched(w1, t1, psi_tot, state, cfg)
        
        w2_temp = 0.75 * w + 0.25 * (w1 + dt * rhs_w)
        t2_temp = {name: 0.75 * tracers[name] + 0.25 * (t1[name] + dt * rhs_tracers[name]) for name in tracer_names}
        w2, t2  = apply_bcs(w2_temp, t2_temp, particle_mask=pm)

        # ── STAGE 3 ──────────────────────────────────────────────────────────
        psi_pert = get_psi_pert(w2, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_tracers = get_rhs_batched(w2, t2, psi_tot, state, cfg)
        
        w_temp = (1/3) * w + (2/3) * (w2 + dt * rhs_w)
        t_temp = {name: (1/3) * tracers[name] + (2/3) * (t2[name] + dt * rhs_tracers[name]) for name in tracer_names}
        w, tracers = apply_bcs(w_temp, t_temp, particle_mask=pm)

        u_full.zero_()
        v_full.zero_()
        u_full[:, 1:-1] = (psi_tot[:, 2:] - psi_tot[:, :-2]) * state['inv_2dy']
        v_full[1:-1, :] = -(psi_tot[2:, :] - psi_tot[:-2, :]) * state['inv_2dx']

        # ── Snapshots ────────────────────────────────────────────────────────
        if n % snapshot_interval == 0:
            # We extract just the 'o2' and 'n2o' tensors to pass to plotting.py
            c_snapshots.append(tracers['o2'].cpu().numpy().astype(np.float32))
            n2o_snapshots.append(tracers['n2o'].cpu().numpy().astype(np.float32))
            no3_snapshots.append(tracers['no3'].cpu().numpy().astype(np.float32))
            no2_snapshots.append(tracers['no2'].cpu().numpy().astype(np.float32))
            n2_snapshots.append(tracers['n2'].cpu().numpy().astype(np.float32))
            nh4_snapshots.append(tracers['nh4'].cpu().numpy().astype(np.float32))
            doc_snapshots.append(tracers['doc'].cpu().numpy().astype(np.float32))
            poc_snapshots.append(tracers['poc'].cpu().numpy().astype(np.float32)) 

            w_snapshots.append(w.cpu().numpy().astype(np.float32))
            u_snapshots.append(u_full.cpu().numpy().astype(np.float32))
            v_snapshots.append(v_full.cpu().numpy().astype(np.float32))
            snapshot_times.append(current_time)

            # Crucial for M2 memory stability
            torch.mps.empty_cache()

            # bar()

    total_elapsed = _time.perf_counter() - _loop_start
    print(f"\nSimulation complete in {total_elapsed:.1f}s. Generating animations...")

    return c_snapshots, n2o_snapshots, no3_snapshots, no2_snapshots, n2_snapshots, doc_snapshots, nh4_snapshots, w_snapshots, u_snapshots, v_snapshots, poc_snapshots, snapshot_times