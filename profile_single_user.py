# profile_single_user.py
import argparse
from agent_instrumented import InstrumentedCodingAgent
from datasets import load_dataset

parser = argparse.ArgumentParser(description="Profile SWE-bench container vs execution overhead")
parser.add_argument("--model", default="gpt-4o-mini", help="Model name served by vLLM")
parser.add_argument("--vllm-base-url", default="http://localhost:8000/v1", help="vLLM OpenAI-compatible API URL")
parser.add_argument("--num-tasks", type=int, default=20, help="Number of SWE-bench tasks to run")
parser.add_argument("--use-docker", action="store_true", help="Use Docker containers (requires Docker permissions)")
args = parser.parse_args()

agent = InstrumentedCodingAgent(model=args.model, vllm_base_url=args.vllm_base_url, use_docker=args.use_docker)

# Load SWE-bench tasks
swe_bench = load_dataset("princeton-nlp/SWE-bench_Lite", split="test")
swe_bench_tasks = list(swe_bench)

# Run tasks, collect metrics
results = []
for task in swe_bench_tasks[:args.num_tasks]:
    metrics = agent.run_workflow(task)
    results.extend(metrics)

# Analyze
import pandas as pd
df = pd.DataFrame(results)

print("=== Tool Call Breakdown ===")
print(f"Avg container create:  {df['container_create_time'].mean():.2f}s")
print(f"Avg env setup:         {df['env_setup_time'].mean():.2f}s") 
print(f"Avg execution:         {df['execution_time'].mean():.2f}s")
print(f"Avg cleanup:           {df['cleanup_time'].mean():.2f}s")
print(f"Avg total tool time:   {df['total_time'].mean():.2f}s")
print(f"Init fraction:         {df['init_fraction'].mean():.1%}")
print(f"Avg memory delta:      {df['mem_delta'].mean() / 1e6:.0f} MB")

# KEY NUMBER: What fraction of tool time is initialization?
# Expected: 60-80% is init, only 20-40% is actual execution