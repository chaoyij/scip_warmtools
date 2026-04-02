# agent_instrumented.py
import time, psutil, os, subprocess, tempfile
from openai import OpenAI

class InstrumentedCodingAgent:
    """A coding agent with fine-grained tool execution profiling."""

    def __init__(self, model="gpt-4o-mini", vllm_base_url="http://localhost:8000/v1", use_docker=False):
        self.use_docker = use_docker
        if use_docker:
            import docker
            self.client = docker.from_env()
        self.llm_client = OpenAI(base_url=vllm_base_url, api_key="unused")
        self.model = model
        self.metrics = []

    def llm_call(self, role, *args):
        """Make an LLM call via vLLM OpenAI-compatible API."""
        if role == "planner":
            task = args[0]
            prompt = (
                f"You are a software engineer. Analyze this GitHub issue and produce a concise plan "
                f"to fix it.\n\nRepo: {task['repo']}\n"
                f"Issue: {task['problem_statement']}\n\n"
                f"Respond with a step-by-step plan."
            )
        elif role == "coder":
            plan = args[0]
            prompt = (
                f"You are a software engineer. Write a Python patch to implement this plan:\n\n"
                f"{plan}\n\nRespond with only the code."
            )
        elif role == "fixer":
            code, test_result = args[0], args[1]
            prompt = (
                f"The following code failed tests:\n\n{code}\n\n"
                f"Test output:\n{test_result['output']}\n\n"
                f"Fix the code. Respond with only the corrected code."
            )
        else:
            prompt = str(args)

        t0 = time.time()
        response = self.llm_client.chat.completions.create(
            model=self.model,
            messages=[{"role": "user", "content": prompt}],
            max_tokens=2048,
        )
        llm_time = time.time() - t0
        self.metrics.append({"tool_type": f"llm_{role}", "llm_time": llm_time})
        return response.choices[0].message.content

    def run_workflow(self, task):
        """Plan → Code → Test → (Fix → Retest)* pipeline."""
        plan = self.llm_call("planner", task)
        code = self.llm_call("coder", plan)

        for attempt in range(5):  # max 5 fix attempts
            test_result = self.tool_call("pytest", code)
            if test_result["passed"]:
                break
            fix = self.llm_call("fixer", code, test_result)
            code = fix

        return self.metrics
    
    def tool_call(self, tool_type, code):
        """Execute tool and measure EVERYTHING."""
        if self.use_docker:
            return self._tool_call_docker(tool_type, code)
        return self._tool_call_subprocess(tool_type, code)

    def _tool_call_subprocess(self, tool_type, code):
        """Execute tool in a subprocess (no Docker required)."""
        m = {"tool_type": tool_type, "attempt": len(self.metrics)}

        t0 = time.time()
        mem_before = psutil.virtual_memory().used

        # Phase 1: Create temp directory (analogous to container creation)
        tmpdir = tempfile.mkdtemp(prefix="swe_bench_")
        m["container_create_time"] = time.time() - t0

        # Phase 2: Write code to temp file
        t1 = time.time()
        code_path = os.path.join(tmpdir, "solution.py")
        test_path = os.path.join(tmpdir, "test_solution.py")
        with open(code_path, "w") as f:
            f.write(code)
        with open(test_path, "w") as f:
            f.write(f"import subprocess, sys\nresult = subprocess.run([sys.executable, '{code_path}'], capture_output=True, timeout=30)\nassert result.returncode == 0, result.stderr.decode()\n")
        m["env_setup_time"] = time.time() - t1

        # Phase 3: Run tests
        t2 = time.time()
        result = subprocess.run(
            ["python", "-m", "pytest", test_path, "-x", "--tb=short"],
            capture_output=True, text=True, timeout=60, cwd=tmpdir
        )
        m["execution_time"] = time.time() - t2

        # Phase 4: Cleanup
        t3 = time.time()
        mem_peak = psutil.virtual_memory().used
        import shutil
        shutil.rmtree(tmpdir, ignore_errors=True)
        m["cleanup_time"] = time.time() - t3

        # Memory metrics
        m["mem_delta"] = mem_peak - mem_before
        m["total_time"] = time.time() - t0
        m["init_fraction"] = (m["container_create_time"] + m["env_setup_time"]) / m["total_time"]

        self.metrics.append(m)
        return {"passed": result.returncode == 0, "output": result.stdout + result.stderr}

    def _tool_call_docker(self, tool_type, code):
        """Execute tool in a Docker container."""
        import io, tarfile
        m = {"tool_type": tool_type, "attempt": len(self.metrics)}

        # Phase 1: Container creation
        t0 = time.time()
        mem_before = psutil.virtual_memory().used
        container = self.client.containers.run(
            "python:3.11-slim",
            detach=True,
            command="sleep infinity",
            mem_limit="2g",
            security_opt=["seccomp:unconfined"]
        )
        m["container_create_time"] = time.time() - t0

        try:
            # Phase 2: Environment setup (pip install, copy code)
            t1 = time.time()
            container.exec_run("pip install pytest", timeout=120)
            # Copy code into container as /workspace/solution.py
            tar_buf = io.BytesIO()
            with tarfile.open(fileobj=tar_buf, mode="w") as tar:
                code_bytes = code.encode("utf-8")
                info = tarfile.TarInfo(name="solution.py")
                info.size = len(code_bytes)
                tar.addfile(info, io.BytesIO(code_bytes))
            tar_buf.seek(0)
            container.put_archive("/workspace", tar_buf)
            m["env_setup_time"] = time.time() - t1

            # Phase 3: Run tests
            t2 = time.time()
            result = container.exec_run(
                "python -m pytest /workspace/solution.py -x --tb=short",
                timeout=60
            )
            m["execution_time"] = time.time() - t2
        finally:
            # Phase 4: Cleanup
            t3 = time.time()
            mem_peak = psutil.virtual_memory().used
            container.stop(timeout=5)
            container.remove(force=True)
            m["cleanup_time"] = time.time() - t3

        # Memory metrics
        m["mem_delta"] = mem_peak - mem_before
        m["total_time"] = time.time() - t0
        m["init_fraction"] = (m["container_create_time"] + m["env_setup_time"]) / m["total_time"]

        self.metrics.append(m)
        return {"passed": result.exit_code == 0, "output": result.output.decode("utf-8", errors="replace")}