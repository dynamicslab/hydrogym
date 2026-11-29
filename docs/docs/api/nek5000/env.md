---
sidebar_label: env
title: hydrogym.nek5000.env
---

Core Nek5000 environment with Gymnasium interface.
Single-agent with array-based observations/actions.

Supports two initialization patterns:
1. Hugging Face pattern (recommended): env = NekEnv.from_hf('EnvName', nproc=10)
2. Legacy pattern: env = NekEnv(conf=config_obj)

## NekDivergenceError Objects

```python
class NekDivergenceError(RuntimeError)
```

Raised when the Nek simulation's CFL number blows up during evolve.

The failure is catchable by RL loops and gym wrappers. By the time this is raised the solver side has
already been shut down cleanly (TERMN sent, intercomm freed, MPI
finalized) -- the environment is not usable afterwards.

## NekEnv Objects

```python
class NekEnv(HFEnvConfigMixin, ExternalProcessEnvMixin, gym.Env)
```

Core Nek5000 environment with Gymnasium interface.

This is a single-agent environment where the agent controls multiple
actuators (control points) on the mesh. Observations and actions are
flat arrays representing all actuators.

Supports two initialization patterns:

1. Hugging Face pattern (recommended):
env = NekEnv.from_hf(
'TCFmini_3D_Re180',
nproc=10,
hostfile='',
)

2. Legacy pattern (deprecated):
conf = OmegaConf.load('config.yaml')
env = NekEnv(conf=conf)

Args (Hugging Face pattern via env_config):
environment_name: Name of environment on HuggingFace
nproc: Number of MPI workers for Nek (required)
hostfile: MPI hostfile path (default: '')
mpi_bind_to: MPI bind policy passed to mpirun via MPI.Info
(default: 'none' = unbound; e.g. 'core' binds ranks to cores)
hf_repo_id: HuggingFace repository (default: 'dynamicslab/HydroGym-environments')
use_clean_cache: Use fresh workspace (default: True)
local_fallback_dir: Local directory for offline usage
configuration_file: Override config file path
run_root: Root directory for outputs (default: '.')
run_name: Name for this run (default: '' = no subdirectory, use run_root directly)
reward_agg: Reward aggregation method ("mean", "sum", or "median") - legacy
name, kept working
reward_aggregation: Same as reward_agg, primary name (matches core.py /
Firedrake); takes precedence when both are given
... (runtime overrides for config parameters)

Args (Legacy pattern):
conf: Configuration object (OmegaConf)
run_root: Root directory for run outputs (default: '.')
run_name: Name for this run (default: no subdirectory, use run_root directly)
reward_agg: How to aggregate per-actuator rewards ("mean", "sum", or "median")

#### \_\_init\_\_

```python
def __init__(conf: Optional[Config] = None,
             env_config: Optional[Dict] = None,
             run_root: str = ".",
             run_name: Optional[str] = None,
             reward_agg: str = "mean",
             reward_aggregation: Optional[str] = None,
             **kwargs)
```

Initialize NekEnv with either legacy conf or MAIA env_config pattern.

**Arguments**:

- `conf` - Legacy OmegaConf object (deprecated)
- `env_config` - Configuration dict of the Hugging Face pattern (recommended)
- `run_root` - Output directory root (default: '.')
- `run_name` - Run name; None or '' = no subdirectory, use run_root directly
- `reward_agg` - Reward aggregation method ('mean', 'sum' or 'median'; legacy name)
- `reward_aggregation` - Same as reward_agg (takes precedence when both are given)
- `**kwargs` - Additional parameters (for backward compatibility)
  

**Raises**:

- `ValueError` - If both 'conf' and 'env_config' are given, or an invalid
  reward aggregation is requested.
- `UserWarning` - If **kwargs is non-empty -- these are accepted for
  backward compatibility but have NO effect; runtime overrides
  belong in env_config (see NekEnv.from_hf).

#### from\_hf

```python
@classmethod
def from_hf(cls,
            environment_name: str,
            nproc: int,
            hostfile: str = "",
            **kwargs)
```

Create environment from HuggingFace Hub (Hugging Face pattern).

**Arguments**:

- `environment_name` - Name of the environment (e.g., 'TCFmini_3D_Re180')
- `nproc` - Number of MPI workers for Nek (required)
- `hostfile` - MPI hostfile path (default: '')
- `**kwargs` - Additional env_config parameters:
  - hf_repo_id: HF repository (default: 'dynamicslab/HydroGym-environments')
  - use_clean_cache: Fresh workspace (default: True)
  - local_fallback_dir: Local directory
  - configuration_file: Override config path
  - run_root: Output directory (default: '.')
  - run_name: Run name (default: no subdirectory, use run_root directly)
  - reward_agg: 'mean', 'sum', or 'median' (default: 'mean'); legacy name
  - reward_aggregation: same as reward_agg, primary name (takes precedence)
  - normalize_input: Override normalization strategy (shorthand)
  - nb_interactions: Override episode length (shorthand)
  - random_init: Override IC randomization (shorthand)
  - rescale_actions: Override action rescaling (shorthand)
  - rew_mode: Override reward mode (shorthand)
  - '&lt;section>.&lt;param>': Override ANY existing config-tree entry by
  dotted path (e.g. 'simulation.walltime'); unknown paths raise
  ConfigError
  

**Returns**:

  NekEnv instance
  

**Example**:

  env = NekEnv.from_hf('TCFmini_3D_Re180', nproc=10)
  
  env = NekEnv.from_hf(
  'TCFmini_3D_Re180',
  nproc=10,
  hostfile='hosts.txt',
  use_clean_cache=True,
  normalize_input='utau',
  )

#### reset

```python
def reset(seed=None, options=None) -> Tuple[np.ndarray, dict]
```

Reset the environment.

#### step

```python
def step(action: np.ndarray) -> Tuple[np.ndarray, float, bool, bool, dict]
```

Step the environment.

**Arguments**:

- `action` - Flat array of actions for all actuators, shape (n_actuators,)
  

**Returns**:

- `observation` - Flat array of observations, shape (n_actuators * obs_per_actuator,)
- `reward` - Scalar reward
- `terminated` - Always False for Nek (physics failure raises
  NekDivergenceError from _evolve instead)
- `truncated` - Whether the episode budget was reached (simulation
  end time tmax or nb_interactions RL steps)
- `info` - Additional information

#### render

```python
def render(mode="human")
```

Render the environment (not implemented).

#### close

```python
def close()
```

Close the environment.

Sends the termination request to the Nek5000 ranks and finalises MPI (`MPI.Finalize`): the MPMD job ends
with the environment, so create one `NekEnv` per process and close it last.

## RingBuffer Objects

```python
class RingBuffer()
```

N-dimensional ring buffer using numpy arrays.

#### \_\_init\_\_

```python
def __init__(length, dim=1)
```

Allocate the backing array.

**Arguments**:

- `length` - Number of entries the buffer holds before wrapping.
- `dim` - Shape of each entry (an int, or a tuple of axis sizes);
  defaults to scalar entries.

#### extend

```python
def extend(x)
```

Add array x to ring buffer.

#### get

```python
def get()
```

Return first-in-first-out data in the ring buffer.

#### average

```python
def average()
```

Return average of entries in the ring buffer.

