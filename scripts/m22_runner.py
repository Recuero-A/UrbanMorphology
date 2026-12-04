"""M22 pipeline runner: runs the stages of configs/m22_pipeline.json one after another, many jobs at a time, on one
machine (the lab server), and survives being stopped.

Stage scripts follow one contract (scripts/m22_e0_diagnosis.py and friends):
    <script> list            one job id per line
    <script> pending         (optional, `"pending": true` in the stage) ids without a result; else `done <id>` per id
    <script> run <id>        one job, single-threaded, result written atomically; a no-op if the result exists
    <script> summarize       (optional) once, after every job of the stage has finished

Checkpoints: a job's result file is its checkpoint. A killed runner (or a killed job) loses at most the jobs that were
running; on restart the runner asks each stage what is still pending and adopts jobs of a previous runner that are still
alive (by pid and command line) instead of starting them twice.

Control while it runs (read every POLL s; nothing restarts):
    python scripts/m22_runner.py cores 16     at most 16 jobs; above that the newest jobs are paused (SIGSTOP, no work lost)
                                              and resumed (SIGCONT) when cores are given back
    python scripts/m22_runner.py pause        pause every job;  resume  undoes it
    python scripts/m22_runner.py stop         let running jobs finish, start no new one, then exit
    python scripts/m22_runner.py status       stages, jobs done / running / paused / failed, cores
    python scripts/m22_runner.py start        start the runner detached (nohup, setsid); its log is outputs/m22/run/runner.log

The core count is also capped by the machine: never more than (cpu count - 2 - load of other users), so the runner
backs off by itself when someone else needs the server. Jobs run under `nice -n 10`, a job retries twice, a job that
fails three times is recorded and skipped (the stage summary says so); a stage starts when the stages it waits for are
finished (`after`), and `max_jobs` caps one stage's share (E1 is network-bound).
"""
from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PIPE = Path(os.environ.get("M22_PIPELINE", ROOT / "configs" / "m22_pipeline.json"))
RUN = Path(os.environ.get("M22_RUN", ROOT / "outputs" / "m22" / "run"))
CTL, STATE, LOG = RUN / "control.json", RUN / "state.json", RUN / "runner.log"
POLL, RETRIES, MEM_GB = 10, 2, 4.0


def put_json(f: Path, obj):
    f.parent.mkdir(parents=True, exist_ok=True)
    tmp = f.with_name(f.name + ".tmp")
    tmp.write_text(json.dumps(obj, indent=1))
    os.replace(tmp, f)


def get_json(f: Path, default):
    try:
        return json.loads(f.read_text())
    except (OSError, ValueError):
        return default


def log(msg: str):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with open(LOG, "a") as fh:
        fh.write(line + "\n")


def control() -> dict:
    return {"cores": 16, "pause": False, "stop": False, **get_json(CTL, {})}


def script(st: dict, *args) -> list:
    return [st.get("python", sys.executable), str(ROOT / st["script"]), *st.get("args", []), *args]   # "python": per-stage venv


def ask(st: dict, *args) -> subprocess.CompletedProcess:
    return subprocess.run(script(st, *args), cwd=ROOT, capture_output=True, text=True, env=job_env(st))


def job_env(st: dict) -> dict:
    env = {**os.environ, **{k: str(v) for k, v in st.get("env", {}).items()}}
    for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
        env.setdefault(v, "1")
    return env


def pending(st: dict) -> list:
    if st.get("pending"):                                         # the stage says its script has `pending`
        r = ask(st, "pending")
        if r.returncode != 0:
            raise RuntimeError(f"{st['name']}: pending failed: {r.stderr[-300:]}")
        return r.stdout.split()
    ids = ask(st, "list").stdout.split()
    return [j for j in ids if ask(st, "done", j).returncode != 0]


def machine_cap(ours: int) -> int:
    """cores we may use: cpu count - 2 - what other users keep busy (1-min load minus our running jobs)."""
    other = max(0.0, os.getloadavg()[0] - ours)
    return max(1, int(os.cpu_count() - 2 - other))


def mem_ok() -> bool:
    try:
        avail = next(int(l.split()[1]) for l in open("/proc/meminfo") if l.startswith("MemAvailable"))
        return avail / 2**20 > MEM_GB
    except (OSError, StopIteration):
        return True


def alive(pid: int, needle: str) -> bool:
    try:
        return needle in Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
    except OSError:
        return False


class Runner:
    def __init__(self):
        self.stages = json.loads(PIPE.read_text())["stages"]
        old = get_json(STATE, {})
        self.done = set(old.get("finished_stages", []))
        self.failed = old.get("failed", {})                       # "stage/id" -> tries
        self.running = {}                                         # "stage/id" -> {pid, t0, paused}
        for k, r in old.get("running", {}).items():               # adopt a previous runner's live jobs
            if alive(r["pid"], k.split("/", 1)[1]):
                self.running[k] = {**r, "proc": None}
                log(f"adopted {k} (pid {r['pid']})")
        self.queue = {}                                           # stage -> pending ids
        self.cap = 0

    def ready(self, st) -> bool:
        return st["name"] not in self.done and all(a in self.done for a in st.get("after", []))

    def save(self):
        put_json(STATE, {"finished_stages": sorted(self.done), "failed": self.failed, "cores_effective": self.cap,
                         "running": {k: {x: v for x, v in r.items() if x != "proc"} for k, r in self.running.items()},
                         "pending": {s: len(q) for s, q in self.queue.items()}, "updated": time.time(),
                         "runner_pid": os.getpid()})

    def reap(self):
        for k, r in list(self.running.items()):
            p = r["proc"]
            code = p.poll() if p else (None if alive(r["pid"], k.split("/", 1)[1]) else 0)
            if code is None:
                continue
            del self.running[k]
            name, jid = k.split("/", 1)
            st = next(s for s in self.stages if s["name"] == name)
            if code == 0 and ask(st, "done", jid).returncode == 0:
                log(f"done   {k} ({time.time() - r['t0']:.0f} s)")
                self.failed.pop(k, None)
            else:
                n = self.failed[k] = self.failed.get(k, 0) + 1
                log(f"FAILED {k} exit {code} (try {n} of {RETRIES + 1})")
                if n <= RETRIES:
                    self.queue.setdefault(name, []).append(jid)

    def throttle(self, ctl):
        active = [k for k, r in self.running.items() if not r["paused"]]
        want = 0 if ctl["pause"] else self.cap
        for k in sorted(active, key=lambda k: -self.running[k]["t0"])[:max(0, len(active) - want)]:
            os.kill(self.running[k]["pid"], signal.SIGSTOP)
            self.running[k]["paused"] = True
            log(f"paused {k}")
        for k in sorted((k for k, r in self.running.items() if r["paused"]), key=lambda k: self.running[k]["t0"]):
            if len([r for r in self.running.values() if not r["paused"]]) >= want:
                break
            os.kill(self.running[k]["pid"], signal.SIGCONT)
            self.running[k]["paused"] = False
            log(f"resumed {k}")

    def launch(self, ctl):
        if ctl["pause"] or ctl["stop"]:
            return
        for st in self.stages:
            if not self.ready(st):
                continue
            name = st["name"]
            if name not in self.queue:
                self.queue[name] = [j for j in pending(st) if f"{name}/{j}" not in self.running]
                log(f"stage  {name}: {len(self.queue[name])} jobs pending")
            q = self.queue[name]
            mine = lambda: sum(k.startswith(name + "/") for k in self.running)
            while q and len(self.running) < self.cap and mine() < st.get("max_jobs", 10**6) and mem_ok():
                jid = q.pop(0)
                k = f"{name}/{jid}"
                if k in self.running or self.failed.get(k, 0) > RETRIES:
                    continue
                out = open(RUN / "jobs" / f"{name}__{jid.replace('/', '_')}.log", "a")
                p = subprocess.Popen(["nice", "-n", str(st.get("nice", 10)), *script(st, "run", jid)], cwd=ROOT,
                                     stdout=out, stderr=subprocess.STDOUT, env=job_env(st), start_new_session=True)
                self.running[k] = {"pid": p.pid, "t0": time.time(), "paused": False, "proc": p}
                log(f"start  {k} (pid {p.pid})")
            if not q and not any(k.startswith(name + "/") for k in self.running):
                if st.get("summarize"):
                    r = ask(st, "summarize")
                    log(f"summary {name}: exit {r.returncode} {r.stdout[-300:].strip()} {r.stderr[-300:].strip()}")
                bad = [k for k, n in self.failed.items() if k.startswith(name + "/") and n > RETRIES]
                log(f"stage  {name} finished" + (f"; {len(bad)} jobs failed 3 times: {bad}" if bad else ""))
                self.done.add(name)
                del self.queue[name]

    def loop(self):
        (RUN / "jobs").mkdir(parents=True, exist_ok=True)
        log(f"runner up, pid {os.getpid()}, {len(self.stages)} stages, {len(self.done)} already finished")
        while True:
            ctl = control()
            self.reap()
            self.cap = min(int(ctl["cores"]), machine_cap(len([r for r in self.running.values() if not r["paused"]])))
            self.throttle(ctl)
            self.launch(ctl)
            self.save()
            if all(s["name"] in self.done for s in self.stages) or (ctl["stop"] and not self.running):
                log("runner exits: " + ("all stages finished" if not ctl["stop"] else "stop requested"))
                return
            time.sleep(POLL)


def main() -> int:
    cmd = sys.argv[1] if len(sys.argv) > 1 else "status"
    ctl = get_json(CTL, {})
    if cmd == "loop":
        Runner().loop()
    elif cmd == "start":
        s = get_json(STATE, {})
        if s.get("runner_pid") and alive(s["runner_pid"], "m22_runner.py"):
            print(f"already running (pid {s['runner_pid']})")
            return 1
        put_json(CTL, {**ctl, "stop": False, "pause": False})
        RUN.mkdir(parents=True, exist_ok=True)
        p = subprocess.Popen(["nohup", sys.executable, __file__, "loop"], cwd=ROOT, stdout=open(RUN / "runner.out", "a"),
                             stderr=subprocess.STDOUT, start_new_session=True)
        print(f"runner started, pid {p.pid}")
    elif cmd == "cores":
        put_json(CTL, {**ctl, "cores": int(sys.argv[2])})
        print(f"cores set to {sys.argv[2]} (applied within {POLL} s)")
    elif cmd in ("pause", "resume", "stop"):
        put_json(CTL, {**ctl, "pause": cmd == "pause", "stop": cmd == "stop" or ctl.get("stop", False)})
        print(f"{cmd} requested")
    else:
        s = get_json(STATE, {})
        print(json.dumps({"control": control(), **{k: s.get(k) for k in ("cores_effective", "finished_stages",
              "pending", "failed", "runner_pid")}, "running": len(s.get("running", {})),
              "paused": sum(r["paused"] for r in s.get("running", {}).values()),
              "updated_s_ago": round(time.time() - s.get("updated", 0))}, indent=1))
        os.system(f"tail -n 8 {LOG}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
