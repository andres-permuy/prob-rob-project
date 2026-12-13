"""Run a sweep: many isolated Gazebo trials in parallel, then validate, replay and score each.

    python -m eskf_sim.run_sweep <sweep.yaml | library name> [--dry-run] [--parallel N]
              [--output-root DIR] [--only SUBSTR] [--no-post] [--force-post]

Run it as ``python -m`` inside the eval venv with the ROS workspace sourced: replay/scoring
import pandas, pyarrow and mcap in-process (the colcon-installed ``run_sweep`` script uses
the system python, which lacks them unless --no-post). Each trial itself is
``ros2 launch eskf_sim trial_launch.py``.

Per trial (plan §5):
  * resume: a trial whose DONE exists and whose metadata param_hash matches is not re-simulated;
  * isolation: its own process group, ROS_DOMAIN_ID = domain_base + worker, a unique GZ_PARTITION;
  * teardown: SIGINT -> SIGTERM -> SIGKILL on the group, then any process still carrying the
    trial's GZ_PARTITION in its environment is killed (only ours, never other gz instances);
  * validate_bag writes DONE; a failed attempt is moved to <sweep>/_failed/ and retried;
  * post-trial: replay every offline_grid point (+ replay_variants) and write metrics.csv;
  * every attempt is appended to <sweep>/manifest.jsonl.
"""
from __future__ import annotations

import argparse
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import threading
import time
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import yaml

from eskf_odom import contracts as c
from eskf_sim.sweep_spec import Sweep, TrialSpec, estimate_wall_s, load_sweep
from eskf_sim.trajectory import load_trajectory, resolve_trajectory

_print_lock = threading.Lock()
_manifest_lock = threading.Lock()


def log(msg: str) -> None:
    with _print_lock:
        print(time.strftime('%H:%M:%S'), msg, flush=True)


def trajectory_seconds(sweep: Sweep) -> dict[str, float]:
    return {t: load_trajectory(resolve_trajectory(t)).total_s
            for t in sorted({s.trajectory for s in sweep.trials})}


def is_done(trial_dir: Path, spec: TrialSpec) -> bool:
    meta = trial_dir / c.METADATA_FILE
    if not (trial_dir / c.DONE_FILE).exists() or not meta.exists():
        return False
    return (yaml.safe_load(meta.read_text()) or {}).get('param_hash') == spec.param_hash


def partition_processes(partition: str):
    import psutil
    out = []
    for p in psutil.process_iter(['pid']):
        try:
            if p.pid != os.getpid() and p.environ().get('GZ_PARTITION') == partition:
                out.append(p)
        except (psutil.NoSuchProcess, psutil.AccessDenied, psutil.ZombieProcess):
            continue
    return out


def kill_partition(partition: str) -> int:
    import psutil
    procs = partition_processes(partition)
    for p in procs:
        try:
            p.kill()
        except psutil.NoSuchProcess:
            pass
    psutil.wait_procs(procs, timeout=5)
    return len(procs)


def stop_group(proc: subprocess.Popen) -> None:
    """SIGINT (lets rosbag2 finalize) -> SIGTERM -> SIGKILL on the trial's process group."""
    for sig, wait in ((signal.SIGINT, 25), (signal.SIGTERM, 10), (signal.SIGKILL, 5)):
        if proc.poll() is not None:
            return
        try:
            os.killpg(proc.pid, sig)
        except ProcessLookupError:
            return
        try:
            proc.wait(timeout=wait)
        except subprocess.TimeoutExpired:
            continue


def append_manifest(sweep_dir: Path, record: dict) -> None:
    with _manifest_lock, open(sweep_dir / 'manifest.jsonl', 'a') as f:
        f.write(json.dumps(record, default=str) + '\n')


def move_failed(sweep_dir: Path, trial_dir: Path, attempt: int) -> Path | None:
    if not trial_dir.exists():
        return None
    dest = sweep_dir / '_failed' / f'{trial_dir.name}.attempt{attempt}'
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists():
        shutil.rmtree(dest)
    shutil.move(str(trial_dir), str(dest))
    return dest


def simulate(spec: TrialSpec, trial_dir: Path, worker: int, attempt: int, sweep: Sweep,
             total_s: float) -> dict:
    ex = sweep.execution
    partition = f'eskf_{spec.param_hash}_a{attempt}_{os.getpid()}'
    env = dict(os.environ, ROS_DOMAIN_ID=str(int(ex['domain_base']) + worker),
               GZ_PARTITION=partition)
    trial_dir.mkdir(parents=True, exist_ok=True)
    hard_timeout = 90.0 + 3.0 * total_s / spec.rtf + float(ex['timeout_margin_s'])
    cmd = ['ros2', 'launch', 'eskf_sim', 'trial_launch.py', *spec.launch_args(trial_dir)]
    t0 = time.monotonic()
    timed_out = False
    with open(trial_dir / 'launch.log', 'w') as logf:
        proc = subprocess.Popen(cmd, env=env, stdout=logf, stderr=subprocess.STDOUT,
                                stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            proc.wait(timeout=hard_timeout)
        except subprocess.TimeoutExpired:
            timed_out = True
        stop_group(proc)
    leftovers = kill_partition(partition)
    return {'returncode': proc.returncode, 'timed_out': timed_out, 'leftovers_killed': leftovers,
            'wall_s': round(time.monotonic() - t0, 1), 'partition': partition,
            'domain_id': env['ROS_DOMAIN_ID']}


def post_trial(trial_dir: Path, sweep: Sweep) -> dict:
    """Replay every offline point (+ variants) and score it. Returns {grid: wall_s}."""
    from eskf_odom.replay_bag import read_inputs, replay_trial
    from eskf_eval.trial import evaluate_trial

    inputs = read_inputs(trial_dir / c.BAG_DIR)
    jobs = [(o, [], '') for o in sweep.offline_grid]
    jobs += [(sweep.offline_grid[0], ov, tag) for tag, ov in sweep.replay_variants.items()]
    out = {}
    for o, ov, tag in jobs:
        t = time.monotonic()
        s = replay_trial(trial_dir, o['enc_std'], o['imu_noise_scale'], overrides=ov, tag=tag,
                         inputs=inputs)
        evaluate_trial(trial_dir, s['offline_grid_id'], plots=False)
        out[s['offline_grid_id']] = round(time.monotonic() - t, 2)
    return out


def run_one(spec: TrialSpec, sweep: Sweep, workers: queue.Queue, total_s: float,
            post: bool, force_post: bool, post_pool=None) -> dict:
    sweep_dir = sweep.sweep_dir
    trial_dir = sweep_dir / spec.name
    rec = {'trial': spec.name, 'trajectory': spec.trajectory, 'seed': spec.seed,
           'params': spec.params, 'param_hash': spec.param_hash}
    attempts = 1 + int(sweep.execution['retries'])
    if is_done(trial_dir, spec):
        rec.update(status='skipped_done')
    else:
        rec['status'] = 'failed'
        for attempt in range(1, attempts + 1):
            if trial_dir.exists():
                move_failed(sweep_dir, trial_dir, attempt - 1)
            worker = workers.get()
            try:
                sim = simulate(spec, trial_dir, worker, attempt, sweep, total_s)
            finally:
                workers.put(worker)
            from eskf_sim.validate_bag import validate
            try:
                ok = validate(trial_dir)
            except Exception as e:  # unreadable/truncated bag
                ok, sim['validate_error'] = False, repr(e)
            append_manifest(sweep_dir, {**rec, 'attempt': attempt, 'event': 'simulated',
                                        'ok': ok, **sim, 'time': time.strftime('%FT%T')})
            log(f"{'OK  ' if ok else 'FAIL'} {spec.name} attempt {attempt} "
                f"({sim['wall_s']} s{', TIMEOUT' if sim['timed_out'] else ''})")
            if ok:
                rec['status'] = 'simulated'
                break
        else:
            move_failed(sweep_dir, trial_dir, attempts)
            return rec
    if post:
        need = force_post or any(
            not (trial_dir / c.EST_DIR / g / 'metrics.csv').exists()
            for g in _grid_ids(sweep))
        if need:
            try:
                if post_pool is not None:   # CPU-bound: run in a worker process, not this thread
                    rec['post'] = post_pool.submit(post_trial, trial_dir, sweep).result()
                else:
                    rec['post'] = post_trial(trial_dir, sweep)
            except Exception:
                rec['status'] = 'post_failed'
                rec['error'] = traceback.format_exc(limit=3)
                log(f'POST FAIL {spec.name}: {rec["error"].splitlines()[-1]}')
            append_manifest(sweep_dir, {**rec, 'event': 'post', 'time': time.strftime('%FT%T')})
    return rec


def _grid_ids(sweep: Sweep) -> list[str]:
    from eskf_odom.core.noise_models import offline_grid_id
    ids = [offline_grid_id(o['enc_std'], o['imu_noise_scale']) for o in sweep.offline_grid]
    base = ids[0]
    return ids + [f'{base}_{tag}' for tag in sweep.replay_variants]


def foreign_gz_count() -> int:
    import psutil
    n = 0
    for p in psutil.process_iter(['cmdline']):
        cl = p.info.get('cmdline') or []
        if len(cl) >= 2 and Path(cl[0]).name.startswith('gz') and 'sim' in cl[1:3]:
            n += 1
    return n


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description='Run a sweep of isolated Gazebo trials.')
    ap.add_argument('sweep')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--parallel', type=int, default=None)
    ap.add_argument('--output-root', default=None)
    ap.add_argument('--only', default='', help='run only trials whose name contains this')
    ap.add_argument('--no-post', action='store_true', help='simulate + validate only')
    ap.add_argument('--force-post', action='store_true', help='re-replay even if metrics exist')
    ap.add_argument('--post-workers', type=int, default=12,
                    help='processes for replay/scoring (0 = in the trial thread)')
    a = ap.parse_args(argv)

    sweep = load_sweep(a.sweep, a.output_root)
    if a.parallel:
        sweep.execution['parallel'] = a.parallel
    specs = [s for s in sweep.trials if a.only in s.name]
    secs = trajectory_seconds(sweep)
    sweep_dir = sweep.sweep_dir
    todo = [s for s in specs if not is_done(sweep_dir / s.name, s)]
    est = estimate_wall_s(Sweep(**{**sweep.__dict__, 'trials': todo}), secs)
    log(f'sweep {sweep.name}: {len(specs)} trials ({len(specs) - len(todo)} already done), '
        f'{len(sweep.offline_grid)} offline points + {len(sweep.replay_variants)} variants, '
        f"parallel {sweep.execution['parallel']}, est. {est / 60:.1f} min -> {sweep_dir}")
    if a.dry_run:
        for s in specs:
            print(('done ' if s not in todo else 'todo ') + s.name)
        return
    sweep_dir.mkdir(parents=True, exist_ok=True)
    (sweep_dir / 'sweep.yaml').write_text(yaml.safe_dump(sweep.source, sort_keys=False))
    if foreign_gz_count():
        log(f'WARNING: {foreign_gz_count()} gz sim process(es) already running; they will '
            'compete for CPU (isolation by GZ_PARTITION still holds)')
    par = int(sweep.execution['parallel'])
    workers: queue.Queue = queue.Queue()
    for w in range(par):
        workers.put(w)
    t0 = time.monotonic()
    results = []
    post_pool = None
    if not a.no_post and a.post_workers > 0:
        import multiprocessing as mp
        from concurrent.futures import ProcessPoolExecutor
        post_pool = ProcessPoolExecutor(a.post_workers, mp_context=mp.get_context('spawn'))
    # Trial threads: `par` simulate at once (worker queue), the rest wait on replay/scoring
    # in the process pool, so post-processing overlaps the next simulations.
    n_threads = par + (a.post_workers if post_pool else max(1, par // 2))
    with ThreadPoolExecutor(max_workers=n_threads) as pool:
        futs = {pool.submit(run_one, s, sweep, workers, secs[s.trajectory], not a.no_post,
                            a.force_post, post_pool): s for s in specs}
        for f in as_completed(futs):
            try:
                results.append(f.result())
            except Exception:
                log(f'ERROR {futs[f].name}: {traceback.format_exc(limit=3)}')
                results.append({'trial': futs[f].name, 'status': 'error'})
    if post_pool is not None:
        post_pool.shutdown()
    counts: dict[str, int] = {}
    for r in results:
        counts[r['status']] = counts.get(r['status'], 0) + 1
    log(f'finished in {(time.monotonic() - t0) / 60:.1f} min: {counts}')
    if not a.no_post:
        try:
            from eskf_eval.collect import collect_sweep
            df = collect_sweep(sweep_dir)
            log(f'collected {len(df)} metric rows -> {sweep_dir / "metrics_all.csv"}')
        except Exception as e:
            log(f'collect failed: {e!r}')
    sys.exit(0 if all(r['status'] in ('simulated', 'skipped_done') for r in results) else 1)


if __name__ == '__main__':
    main()
