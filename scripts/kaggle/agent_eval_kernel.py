"""Kaggle GPU kernel (T4): end to end agent evaluation.

The laptop throttles under hours of local inference, so the agent eval runs here:
Ollama serves the model on one T4, Neo4j Community runs from the tarball, the graph is
rebuilt from the same gold parquet files, then evidence.evaluate scores every question.
The bundle (src, eval, data/export, data/index) comes in as a private dataset built by
scripts/kaggle/push_eval.sh. Results land in /kaggle/working/results.
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile
import time

WORK = "/kaggle/working/app"
MODEL = os.environ.get("LLM_MODEL", "qwen3:8b")
NEO4J = "neo4j-community-5.26.0"


def sh(cmd, **kw):
    print(f"$ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True, **kw)


# Kaggle may hand the bundle over as the archive or already extracted
os.makedirs(WORK, exist_ok=True)
archives = glob.glob("/kaggle/input/**/bundle.tar.gz", recursive=True)
extracted = glob.glob("/kaggle/input/**/src/evidence/agent.py", recursive=True)
if archives:
    with tarfile.open(archives[0]) as tar:
        tar.extractall(WORK)
elif extracted:
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(extracted[0]))), WORK, dirs_exist_ok=True)
else:
    sh("find /kaggle/input -maxdepth 4 | head -50")
    raise SystemExit("bundle not found")

sh(f"{sys.executable} -m pip install -q langgraph==1.2.19 langchain-core==1.7.4 langchain-ollama==1.1.0 "
   "langchain-openai==1.7.3 neo4j==6.4.1 rank-bm25==0.2.2")
sh("(apt-get update -qq && apt-get install -y -qq zstd openjdk-17-jre-headless) > /tmp/apt.log 2>&1")

# Neo4j 5.26 LTS runs on Java 17 (the laptop uses 2026.10 on Java 21; same Cypher and driver)
sh(f"curl -fsSL https://dist.neo4j.org/{NEO4J}-unix.tar.gz | tar xz -C /tmp")
sh(f"/tmp/{NEO4J}/bin/neo4j-admin dbms set-initial-password glp1evidence")
sh(f"/tmp/{NEO4J}/bin/neo4j start")

sh("curl -fsSL https://ollama.com/install.sh | sh > /tmp/ollama_install.log 2>&1")
env = dict(os.environ, CUDA_VISIBLE_DEVICES="0", OLLAMA_HOST="127.0.0.1:11434")
server = subprocess.Popen(["ollama", "serve"], env=env, stdout=open("/tmp/ollama.log", "w"), stderr=subprocess.STDOUT)
time.sleep(10)
sh(f"ollama pull {MODEL} > /dev/null 2>&1")
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")

for _ in range(30):  # wait for bolt
    if subprocess.run("curl -s localhost:7474 > /dev/null", shell=True).returncode == 0:
        break
    time.sleep(5)

run_env = dict(os.environ, EVIDENCE_ROOT=WORK, PYTHONPATH=f"{WORK}/src", LLM_MODEL=MODEL, TOKENIZERS_PARALLELISM="false")
sh(f"cd {WORK} && {sys.executable} -m evidence.graph", env=run_env)
runs = [  # (code dir, question file, results dir)
    ("src", "eval/questions.jsonl", "eval/results"),
    ("src", "eval/holdout.jsonl", "eval/results/holdout"),
    ("src_v1", "eval/holdout.jsonl", "eval/results/holdout_v1"),
]
# a bundle may limit the runs, e.g. to rescore only the v1 holdout
sel = f"{WORK}/eval/kaggle_runs.json"
if os.path.exists(sel):
    import json
    keep = set(json.load(open(sel)))
    runs = [r for r in runs if r[2] in keep]
for code, qfile, out in runs:
    if not os.path.isdir(f"{WORK}/{code}"):
        continue
    env = dict(run_env, PYTHONPATH=f"{WORK}/{code}")
    log = f"/kaggle/working/{out.replace('/', '_')}.log"
    sh(f"cd {WORK} && {sys.executable} -m evidence.evaluate agent --questions {qfile} --out {out} > {log} 2>&1; "
       f"tail -30 {log}", env=env)

shutil.copytree(f"{WORK}/eval/results", "/kaggle/working/results", dirs_exist_ok=True)
shutil.copy(f"{WORK}/data/reports/graph_counts.json", "/kaggle/working/results/graph_counts_kaggle.json")
server.terminate()
