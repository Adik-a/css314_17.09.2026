"""Lab 1.1: Process identity, oversubscription and pinning telemetry.

Run (Open MPI):
    mpirun --oversubscribe -np 6 python3 lab01_topology.py
    mpirun --oversubscribe --bind-to core:overload-allowed -np 6 python3 lab01_topology.py

Drop "--oversubscribe" and ":overload-allowed" if you have 6 or more physical
cores. Open MPI 5 syntax: --map-by :OVERSUBSCRIBE --bind-to core:overload-allowed

Why the parent PIDs look this way
---------------------------------
mpirun/mpiexec is a launcher: it starts the Python interpreters, the ranks do
not fork one another. Ranks on one node therefore share a parent PID and have
different PIDs of their own. That parent is the launcher or its per-node
daemon: mpirun itself for local ranks in Open MPI 4, prterun/prted in Open MPI
5, hydra_pmi_proxy in MPICH. The "parent" column shows which applies. Having a
single parent lets the launcher forward stdout, deliver signals and kill the
whole job if one rank fails. On several nodes, expect one parent PID per node.

Affinity comparison
-------------------
The mask is the set of logical CPUs the OS may schedule a rank on.
  * With --oversubscribe, Open MPI normally does not bind, so each rank is
    expected to see every available CPU and may migrate between them.
  * With --bind-to core, each rank is restricted to the logical CPUs of one
    physical core (two IDs with SMT/Hyper-Threading, otherwise one).
  * With more ranks than cores, several ranks get the same mask and
    time-share that core.
Default binding differs between MPI versions, so check this against your logs.

My observations (fill in from your own two runs)
    CPU model / physical cores / logical cores (see lscpu):
    Run 1 affinity sets:
    Run 2 affinity sets:

Captured output, run 1 (normal)
    <paste here>

Captured output, run 2 (--bind-to core)
    <paste here>
"""
import getpass
import hashlib
import os
import socket

from mpi4py import MPI


def affinity():
    """Return the sorted CPU IDs this process may run on, or None if unknown."""
    if hasattr(os, "sched_getaffinity"):
        return sorted(os.sched_getaffinity(0))
    try:
        import psutil
        return sorted(psutil.Process().cpu_affinity())
    except (ImportError, AttributeError):  # macOS has no affinity API
        return None


def process_name(pid):
    try:
        with open(f"/proc/{pid}/comm") as f:
            return f.read().strip()
    except OSError:
        return "?"


def main():
    comm = MPI.COMM_WORLD
    rank, size = comm.Get_rank(), comm.Get_size()

    user, host = getpass.getuser(), socket.gethostname()
    seed = int(hashlib.sha256(f"{user}@{host}".encode()).hexdigest()[:8], 16)

    info = {
        "rank": rank,
        "pid": os.getpid(),
        "ppid": os.getppid(),
        "parent": process_name(os.getppid()),
        "proc": MPI.Get_processor_name(),
        "affinity": affinity(),
    }
    rows = comm.gather(info, root=0)

    if rank != 0:
        return

    print(f"user={user} host={host} S={seed}")
    print(f"ranks={size} logical_cpus={os.cpu_count()}")
    print(MPI.Get_library_version().splitlines()[0].strip("\x00"))
    header = (f"{'rank':>4} {'PID':>8} {'PPID':>8} {'parent':<16} "
              f"{'processor':<20} affinity")
    print(header)
    print("-" * len(header))
    for r in sorted(rows, key=lambda r: r["rank"]):
        print(f"{r['rank']:>4} {r['pid']:>8} {r['ppid']:>8} {r['parent']:<16} "
              f"{r['proc']:<20} {r['affinity']}")


if __name__ == "__main__":
    main()
