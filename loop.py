# loop.py
import torch
import numpy as np
import time as _time
from tqdm import tqdm
from bcs import apply_bcs
from physics import get_psi_pert, get_rhs_batched, bilinear_interp_gpu

def run_simulation(state, cfg, device):
    dt = state['dt']
    w = state['w']
    tracer = state['tracer']
    tracer_n2o = state['tracer_n2o']
    psi_bg = state['psi_bg']
    u_full = state['u_full']
    v_full = state['v_full']
    px_t = state['px_t']
    py_t = state['py_t']

    w_snapshots, c_snapshots, p_snapshots, n2o_snapshots = [], [], [], []
    u_snapshots, v_snapshots = [], []
    snapshot_times = []

    n_steps = int(cfg.Total_Time / dt)
    snapshot_interval = max(1, int(0.015 / dt))

    print(f"Total steps: {n_steps}  |  Snapshot every {snapshot_interval} steps")
    print("Starting SSP-RK3 Loop on M2 GPU...")
    _loop_start = _time.perf_counter()

    for n in tqdm(range(n_steps),
                  desc="Simulating..",
                  ascii="⡀⡄⡆⡇▞▚░▒▓",
                  unit="steps",
                  bar_format='{desc}: {percentage:3.0f}%|{bar:50}| {n_fmt}/{total_fmt} [{elapsed}<{remaining}, {rate_fmt}]'):

        current_time = n * dt
        denit_ramp = 0.0 if current_time < 5.0 else min(1.0, (current_time - 5.0) / 10.0)

        # STAGE 1
        psi_pert = get_psi_pert(w, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_c, rhs_n2o = get_rhs_batched(w, tracer, tracer_n2o, psi_tot, denit_ramp, state, cfg)
        w1, c1, n2o1 = apply_bcs(
            w          + dt * rhs_w,
            tracer     + dt * rhs_c,
            tracer_n2o + dt * rhs_n2o)

        # STAGE 2
        psi_pert = get_psi_pert(w1, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_c, rhs_n2o = get_rhs_batched(w1, c1, n2o1, psi_tot, denit_ramp, state, cfg)
        w2, c2, n2o2 = apply_bcs(
            0.75 * w          + 0.25 * (w1    + dt * rhs_w),
            0.75 * tracer     + 0.25 * (c1    + dt * rhs_c),
            0.75 * tracer_n2o + 0.25 * (n2o1  + dt * rhs_n2o))

        # STAGE 3
        psi_pert = get_psi_pert(w2, state)
        psi_tot  = psi_pert + psi_bg
        rhs_w, rhs_c, rhs_n2o = get_rhs_batched(w2, c2, n2o2, psi_tot, denit_ramp, state, cfg)
        w, tracer, tracer_n2o = apply_bcs(
            (1/3) * w          + (2/3) * (w2    + dt * rhs_w),
            (1/3) * tracer     + (2/3) * (c2    + dt * rhs_c),
            (1/3) * tracer_n2o + (2/3) * (n2o2  + dt * rhs_n2o))

        # Velocity field update
        u_full.zero_()
        v_full.zero_()
        u_full[:, 1:-1] = (psi_tot[:, 2:] - psi_tot[:, :-2]) * state['inv_2dy']
        v_full[1:-1, :] = -(psi_tot[2:, :] - psi_tot[:-2, :]) * state['inv_2dx']

        u_interp = bilinear_interp_gpu(u_full, px_t, py_t, cfg)
        v_interp = bilinear_interp_gpu(v_full, px_t, py_t, cfg)
        px_t.add_(u_interp, alpha=dt)
        py_t.add_(v_interp, alpha=dt)

        mask  = px_t >= cfg.Lx
        n_out = int(mask.sum().item())
        if n_out:
            px_t[mask] = 0.0
            py_t[mask] = torch.empty(n_out, dtype=torch.float32, device=device).uniform_(0.1, cfg.Ly - 0.1)

        # Snapshots
        if n % snapshot_interval == 0:
            c_snapshots.append(tracer.cpu().numpy().astype(np.float32))
            n2o_snapshots.append(tracer_n2o.cpu().numpy().astype(np.float32))
            w_snapshots.append(w.cpu().numpy().astype(np.float32))
            u_snapshots.append(u_full.cpu().numpy().astype(np.float32))
            v_snapshots.append(v_full.cpu().numpy().astype(np.float32))
            p_snapshots.append(np.vstack([px_t.cpu().numpy(), py_t.cpu().numpy()]).astype(np.float32))
            snapshot_times.append(current_time)

            # Crucial for M2 stability
            torch.mps.empty_cache()

    total_elapsed = _time.perf_counter() - _loop_start
    print(f"\nSimulation complete in {total_elapsed:.1f}s. Generating animations...")

    return c_snapshots, n2o_snapshots, w_snapshots, u_snapshots, v_snapshots, p_snapshots, snapshot_times