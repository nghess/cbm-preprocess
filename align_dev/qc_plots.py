"""Diagnostic plots for the reward_state/iti-based alignment.

The start/end zoom panels exist specifically to check precision in the regions
the old ttl_times-based crop was unreliable in.
"""
import numpy as np
import matplotlib.pyplot as plt


def plot_alignment_overlay(session_name, df, ephys_reward_bool, ephys_iti_bool, qc, out_dir, zoom_ms=10000):
    out_dir.mkdir(parents=True, exist_ok=True)
    session_end_ms = len(ephys_reward_bool)
    t = np.arange(len(ephys_reward_bool))

    fig, axes = plt.subplots(3, 1, figsize=(15, 10))

    ax = axes[0]
    ax.plot(t, ephys_reward_bool.astype(int), label='ephys reward_state', alpha=0.6)
    ax.plot(t, ephys_iti_bool.astype(int) * 0.9, label='ephys iti', alpha=0.6)
    ax.scatter(df['timestamp_ms'], df['reward_state'].astype(int), s=1, color='orange',
               label='bonsai reward_state (aligned)', zorder=5)
    ax.scatter(df['timestamp_ms'], df['iti'].astype(int) * 0.9, s=1, color='red',
               label='bonsai iti (aligned)', zorder=5)
    ax.set_title(
        f"{session_name} — full session "
        f"(slope={qc['slope']:.6f}, n_inliers={qc['n_inliers']}, n_outliers={qc['n_outliers']}, "
        f"max resid={qc['residual_max_ms']:.1f}ms)"
    )
    ax.legend(loc='upper right', fontsize=8)
    ax.set_xlabel('ms since Open Ephys start')

    ax = axes[1]
    ax.plot(t[:zoom_ms], ephys_reward_bool[:zoom_ms].astype(int), label='ephys reward_state')
    ax.plot(t[:zoom_ms], ephys_iti_bool[:zoom_ms].astype(int) * 0.9, label='ephys iti')
    mask = df['timestamp_ms'] < zoom_ms
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'reward_state'].astype(int),
               s=10, color='orange', zorder=5, label='bonsai reward_state (aligned)')
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'iti'].astype(int) * 0.9,
               s=10, color='red', zorder=5, label='bonsai iti (aligned)')
    ax.set_title(f'Start of session (first {zoom_ms/1000:.0f}s) — precision check')
    ax.legend(fontsize=8)

    ax = axes[2]
    ax.plot(t[-zoom_ms:], ephys_reward_bool[-zoom_ms:].astype(int), label='ephys reward_state')
    ax.plot(t[-zoom_ms:], ephys_iti_bool[-zoom_ms:].astype(int) * 0.9, label='ephys iti')
    mask = df['timestamp_ms'] > session_end_ms - zoom_ms
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'reward_state'].astype(int),
               s=10, color='orange', zorder=5, label='bonsai reward_state (aligned)')
    ax.scatter(df.loc[mask, 'timestamp_ms'], df.loc[mask, 'iti'].astype(int) * 0.9,
               s=10, color='red', zorder=5, label='bonsai iti (aligned)')
    ax.set_title(f'End of session (last {zoom_ms/1000:.0f}s) — precision check')
    ax.legend(fontsize=8)

    fig.tight_layout()
    out_path = out_dir / f"{session_name.replace('/', '-')}_alignment_qc.png"
    fig.savefig(out_path, dpi=110)
    plt.close(fig)
    return out_path
