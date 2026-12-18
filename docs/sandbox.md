# Sandbox

AutoSim runs two kinds of untrusted processes: the **coding agent**, which writes candidate programs, and the **candidate programs**, which the evaluator runs. This page says what each of them can read on Linux with `bubblewrap` and on macOS. Check your machine with `autosim doctor`: its `sandbox` line says which case applies.

## On every platform

- The evaluator holds the validation and test targets in a trusted parent process and computes every score there. A candidate runs in a child process that receives only the input arrays: never the targets and never a dataset path.
- CPU and wall-clock time of a candidate are limited to 1 hour per evaluation by default (`AUTOSIM_EVAL_CPU_SECONDS`, `AUTOSIM_EVAL_WALL_SECONDS`).
- The coding agent reads the knowledge base through a per-call copy with every test and out-of-distribution value removed. It cannot write a score.
- AutoSim runs the coding agent with its approval prompts turned off, so the agent does not ask before it reads or writes a file.

## Linux with `bubblewrap`

### Coding agent

Each agent call runs in a `bubblewrap` mount namespace in which these folders are replaced by empty folders:

- every application directory given with `--app`, the Git repository that holds it, and the data roots its datasets declare (the folder of the data file with `autosim problem new --data-root`, `data_root` of a `ProblemSpec`);
- the folders listed in `AUTOSIM_SANDBOX_HIDE` (colon-separated);
- the session transcripts of earlier agent calls (`~/.codex/sessions`, `~/.claude/projects`);
- the shared scratch folders and the evaluator's split cache;
- the other run bundles in the same results folder and, in the run's own bundle, the attempts, rollouts, views, state files and KB files.

The agent keeps network access, because it must reach its model provider, and it keeps normal read and write access to every other path on the machine. When subprocess evaluation is active (under either `rollout` or `predict`), AutoSim stages the `train` split once via `python -m autosim_eval stage-train` (requesting only `train` and hardening permissions to `0555`/`0444`) and binds it read-only with `--ro-bind` at `./train_data/` inside each selection, modification, and write-up working directory (`train_samples.npz`, `metadata.json`, `load_train.py`, and `eval_train.py`). Validation and test data remain hidden behind empty mounts. A copy of your data outside the hidden folders stays readable: the original download, an export, a second checkout. Keep the data inside the application repository or a declared data root, remove other copies, or name their folders in `AUTOSIM_SANDBOX_HIDE`:

```sh
export AUTOSIM_SANDBOX_HIDE="$HOME/Downloads/raw-data:$HOME/old-exports"
```

### Candidate programs

The child process runs in its own `bubblewrap` namespace: no network, the whole filesystem read-only except one scratch folder, and the application directory, its repository and its data roots replaced by empty folders. `AUTOSIM_SANDBOX_HIDE` applies to the agent only: a candidate can still read those folders. Julia candidates need this sandbox.

## macOS, and Linux without `bubblewrap`

### Coding agent

There is no operating-system sandbox for the coding agent. It runs with your user account's permissions: it can read every file you can read, the validation and test data included, and write wherever you can. The filtered copy of the knowledge base is the only guard, and it does not stop the agent from opening the data files directly. A native macOS sandbox for the agent is not part of this version.

### Candidate programs

Python candidates run in the child process under an in-process guard (a CPython audit hook). It blocks Python-level opens and listings of the application directory, its repository and its data roots, network connections, and subprocesses. A read from compiled code (a C extension or `ctypes`) bypasses it, so the guard is useful for local checks and is not kernel isolation. Julia candidates are refused.

### Reducing the risk

- Run AutoSim under a dedicated user account that can read only the data of this application, or in a Linux virtual machine or container with `bubblewrap`.
- Keep no other copy of the held-out data in folders your account can read.
- Read the candidate code of the reported version (`autosim simulation show <id>`) and check that it opens no data file.

## Questions

**Can the coding agent read my validation and test data?** On Linux with `bubblewrap`: not inside the application repository, the declared data roots or `AUTOSIM_SANDBOX_HIDE`; only the staged `train` split is mounted read-only at `./train_data/` (`train_samples.npz`, `metadata.json`, `load_train.py`, `eval_train.py`). Any separate unhidden copy on disk remains readable. On macOS: yes, because the agent runs without `bubblewrap` and `./train_data/` is symlinked alongside normal user permissions.

**Can a candidate program read my data?** On Linux with `bubblewrap`: not inside the application repository or the declared data roots, and it has no network. On macOS: Python-level reads of those folders are blocked, reads from compiled code are not.

**Does the coding agent have network access?** Yes, on every platform. Candidate programs have none on Linux with `bubblewrap`; on macOS the in-process guard blocks Python-level connections.

**Can I turn the agent sandbox off?** `AUTOSIM_AGENT_SANDBOX=none` runs the agent without `bubblewrap` on Linux, with the macOS behaviour above ([Run options](run-options.md#environment-variables-settings)).

**Where is the isolation recorded?** The design of the trust boundaries is in [Design](design.md#isolation-candidates-agents-and-the-kb); the hidden folders of an application are listed in [Applications](applications.md#sandbox-visibility-and-provenance).
