import argparse
import os
import sys
import matplotlib
import numpy as np
from common import get_backend, simulate
from config import DT, EPS, G, SEED


def make_disk_particles(n=500, seed=SEED):
    rng = np.random.default_rng(seed)
    r_min = 0.15
    r_max = 1.15
    u = rng.random(n)
    radii = np.sqrt(r_min * r_min + u * (r_max * r_max - r_min * r_min))
    angles = rng.uniform(0.0, 2.0 * np.pi, n)
    z = rng.normal(0.0, 0.03, n)

    pos = np.empty((n, 3), dtype=np.float64)
    pos[:, 0] = radii * np.cos(angles)
    pos[:, 1] = radii * np.sin(angles)
    pos[:, 2] = z

    mass = np.full(n, 1.0 / n, dtype=np.float64)
    enclosed = np.array([np.sum(mass[radii <= r]) for r in radii], dtype=np.float64)
    speed = np.sqrt(G * enclosed / np.sqrt(radii * radii + EPS * EPS))

    vel = np.empty((n, 3), dtype=np.float64)
    vel[:, 0] = -speed * np.sin(angles) + rng.normal(0.0, 0.02, n)
    vel[:, 1] = speed * np.cos(angles) + rng.normal(0.0, 0.02, n)
    vel[:, 2] = rng.normal(0.0, 0.01, n)
    vel -= vel.mean(axis=0)
    return pos, vel, mass


def run_animation(save_path=None, n=500, frames=140, steps_per_frame=8):
    if save_path:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter

    accel = get_backend("numba_parallel")
    pos, vel, mass = make_disk_particles(n=n)
    accel(pos, mass, G, EPS)

    plt.style.use("dark_background")
    fig = plt.figure(figsize=(8, 7), facecolor="#070b12")
    ax = fig.add_subplot(111, projection="3d", facecolor="#070b12")

    speeds = np.linalg.norm(vel, axis=1)
    vmax = float(np.percentile(speeds, 98)) * 1.25
    scatter = ax.scatter(
        pos[:, 0],
        pos[:, 1],
        pos[:, 2],
        c=speeds,
        cmap="plasma",
        s=14,
        alpha=0.88,
        vmin=0.0,
        vmax=vmax,
    )
    cbar = fig.colorbar(scatter, ax=ax, shrink=0.65, pad=0.08)
    cbar.set_label("Particle Speed", color="#e2e8f0")

    limit = 1.4
    ax.set_xlim(-limit, limit)
    ax.set_ylim(-limit, limit)
    ax.set_zlim(-0.6, 0.6)
    ax.set_xlabel("X", color="#94a3b8")
    ax.set_ylabel("Y", color="#94a3b8")
    ax.set_zlabel("Z", color="#94a3b8")
    ax.xaxis.pane.fill = False
    ax.yaxis.pane.fill = False
    ax.zaxis.pane.fill = False
    ax.grid(True, linestyle=":", alpha=0.25)
    title = ax.set_title("3D N-Body Rotating Disk (N=500, t=0.000)", color="#f8fafc", pad=12)

    state = {"pos": pos, "vel": vel}

    def update(frame_idx):
        p_next, v_next = simulate(state["pos"], state["vel"], mass, steps_per_frame, accel, dt=DT)
        state["pos"] = p_next
        state["vel"] = v_next
        cur_speeds = np.linalg.norm(v_next, axis=1)
        scatter._offsets3d = (p_next[:, 0], p_next[:, 1], p_next[:, 2])
        scatter.set_array(cur_speeds)
        ax.view_init(elev=26, azim=(35 + frame_idx * 0.6) % 360)
        sim_time = (frame_idx + 1) * steps_per_frame * DT
        title.set_text(f"3D N-Body Rotating Disk (N={n}, t={sim_time:.3f})")
        return (scatter, title)

    anim = FuncAnimation(fig, update, frames=frames, interval=40, blit=False)
    if save_path:
        out_dir = os.path.dirname(save_path)
        if out_dir:
            os.makedirs(out_dir, exist_ok=True)
        anim.save(save_path, writer=PillowWriter(fps=24))
        plt.close(fig)
        print(f"Saved animation to {save_path}")
    else:
        plt.show()


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--save", nargs="?", const="results/nbody_disk.gif", default=None)
    parser.add_argument("--n", type=int, default=500)
    parser.add_argument("--frames", type=int, default=140)
    parser.add_argument("--steps-per-frame", type=int, default=8)
    args = parser.parse_args(argv)
    run_animation(
        save_path=args.save,
        n=args.n,
        frames=args.frames,
        steps_per_frame=args.steps_per_frame,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
