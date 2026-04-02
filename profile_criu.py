# profile_criu.py
"""Measure: how much faster is CRIU restore vs. cold start?"""

import docker, time, subprocess, uuid

client = docker.from_env()
ckpt_name = f"warm-{uuid.uuid4().hex[:8]}"

# Clean up any leftover container from a previous run
try:
    old = client.containers.get("criu-bench")
    old.stop()
    old.remove(force=True)
except docker.errors.NotFound:
    pass

# Cold start baseline
t0 = time.time()
c = client.containers.run("python:3.11-slim", detach=True,
    name="criu-bench",
    command="sleep infinity",
    network_mode="host",
    privileged=True)
c.exec_run("pip install pytest numpy pandas")
cold_start_time = time.time() - t0
print(f"Cold start: {cold_start_time:.2f}s")

# Create checkpoint (must use docker CLI — Python SDK lacks checkpoint support)
t1 = time.time()
c.exec_run("sync")  # flush filesystem
subprocess.run(
    ["docker", "checkpoint", "create", "criu-bench", ckpt_name],
    check=True
)
checkpoint_time = time.time() - t1
print(f"Checkpoint time: {checkpoint_time:.2f}s")

# Restore from checkpoint
t2 = time.time()
result = subprocess.run(
    ["docker", "start", "--checkpoint", ckpt_name, "criu-bench"],
    capture_output=True, text=True
)
restore_time = time.time() - t2
if result.returncode != 0:
    print(f"Restore stderr: {result.stderr}")
    result.check_returncode()
print(f"Restore time: {restore_time:.2f}s")

# Report
print(f"\nSpeedup: {cold_start_time / restore_time:.1f}x")

c.stop()
c.remove()