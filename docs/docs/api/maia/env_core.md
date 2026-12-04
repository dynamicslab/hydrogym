---
sidebar_label: env_core
title: hydrogym.maia.env_core
---

Core MaiaGym Environment Module
================================

This module provides the base environment class for CFD reinforcement learning
with Hugging Face Hub integration for configuration management.

## MaiaFlowEnv Objects

```python
class MaiaFlowEnv(HFEnvConfigMixin, gym.Env)
```

Base MaiaFlowEnv with Hugging Face Hub integration for configuration management.

This environment provides a Gymnasium-compatible interface for CFD simulations
using the m-AIA solver. It handles:
- Environment data management via Hugging Face Hub
- Configuration file resolution and loading
- MPI communication with the CFD solver
- Observation normalization strategies
- Action space configuration

**Attributes**:

- `environment_name` - Name of the CFD environment configuration.
- `env_data_path` - Path to the local environment data directory.
- `cfg` - OmegaConf configuration object.
- `maiaInterface` - MPI interface for communication with m-AIA.
- `observation_space` - Gymnasium observation space.
- `action_space` - Gymnasium action space.

#### \_\_init\_\_

```python
def __init__(env_config: Dict)
```

Initialize the MaiaFlowEnv environment.

**Arguments**:

- `env_config` - Configuration dictionary containing:
  - environment_name (str): Required. Name of the environment.
  - hf_repo_id (str): HF repository ID. Default: 'dynamicslab/HydroGym-environments'
  - local_fallback_dir (str): Optional local fallback directory.
  - use_clean_cache (bool): Whether to use clean cache. Default: True
  - configuration_file (str): Optional path to config file.
  - is_testing (bool): Whether in testing mode. Default: False
  - probe_locations (list): Probe coordinate locations.
  - obs_normalization_strategy (str): One of 'U_inf', 'probewise_mean_std',
  'none', 'customized'.
  - obs_normalization_seed (int): Optional. Seed of the random actions used to compute the
  'probewise_mean_std' factors; set it (or store the printed factors and use 'customized')
  to make the normalisation reproducible. Default: None (not reproducible).
  - obs_loc (list): Required if strategy is 'customized'.
  - obs_scale (list): Required if strategy is 'customized'.
  - nproc (int): Optional. Expected number of m-AIA solver
  ranks in the MPMD launch. When given, validated against
  the actual MPI world at construction time; a mismatch
  raises a clear `RuntimeError` naming the fix, instead
  of failing confusingly downstream. Omit to skip this
  check (default).
  

**Raises**:

- `ConfigError` - If required configuration is missing or invalid.
- `RuntimeError` - If `nproc` is given and does not match the
  actual number of m-AIA solver ranks in the MPMD job.

#### get\_environment\_files\_info

```python
def get_environment_files_info() -> Dict
```

Get information about where environment files are stored.

Useful for debugging and understanding file locations.

**Returns**:

  Dictionary containing environment name, paths, and file information.

#### configure\_observations

```python
def configure_observations() -> None
```

Configure the number of observations based on observation type and probes.

Sets self.num_outputs based on which observation types are enabled
(forces, u, v, w, rho, p) and the number of probes.

#### setup\_normalization

```python
def setup_normalization() -> None
```

Setup observation normalization factors based on the selected strategy.

Strategies:
- 'U_inf': Normalize by freestream velocity
- 'none': No normalization (loc=0, scale=1)
- 'probewise_mean_std': Compute mean/std from simulation episodes
- 'customized': Use user-provided loc and scale values

**Raises**:

- `ConfigError` - If normalization configuration is invalid.

#### compute\_normalization\_factors

```python
def compute_normalization_factors(zero_actuation: bool = False) -> None
```

Compute normalization factors for observations by running simulation episodes.

Runs several episodes with random (or zero) actuation to collect probe data,
then computes mean and standard deviation for normalization.

**Arguments**:

- `zero_actuation` - If True, use zero actuation. Otherwise, use random actuation.

#### create\_from\_hf\_env

```python
@classmethod
def create_from_hf_env(cls,
                       environment_name: str,
                       hf_repo_id: str = "dynamicslab/HydroGym-environments",
                       local_fallback_dir: Optional[str] = None,
                       **kwargs)
```

Create environment directly from HF environment name.

**Arguments**:

- `environment_name` - Name of environment (e.g., 'Cylinder_2D_Re200').
- `hf_repo_id` - Hugging Face repository ID.
- `local_fallback_dir` - Local fallback directory.
- `**kwargs` - Additional environment configuration parameters.
  

**Returns**:

  Configured MaiaFlowEnv instance.

#### get\_available\_environments

```python
def get_available_environments() -> List[str]
```

Get list of all available environments from HF Hub.

**Returns**:

  List of environment names.

#### update\_environment\_data

```python
def update_environment_data(force_download: bool = False) -> None
```

Update environment data from HF Hub.

**Arguments**:

- `force_download` - Force re-download even if cached.

#### step

```python
def step(
    action: Optional[np.ndarray] = None
) -> Tuple[np.ndarray, float, bool, bool, Dict]
```

Advance the state of the environment by one step.

**Arguments**:

- `action` - Action array with values in [-1, 1], scaled by MAX_CONTROL.
  

**Returns**:

  Tuple of (observation, reward, terminated, truncated, info).
  terminated is always False (no in-band physics-failure signal);
  truncated becomes True once more than max_episode_steps steps have been
  taken, so an episode has max_episode_steps + 1 steps.

#### reset

```python
def reset(seed: Optional[int] = None,
          options: Optional[Dict] = None) -> Tuple[np.ndarray, Dict]
```

Reset the environment to initial state.

**Arguments**:

- `seed` - Optional random seed for reproducibility.
- `options` - Optional reset options.
  

**Returns**:

  Tuple of (initial_observation, info).

#### setup\_actuation\_power

```python
def setup_actuation_power(kind: Optional[str],
                          geometry: Optional[str] = None,
                          model_options: Optional[Dict] = None) -> None
```

Build the actuation-power model of this environment (call at the end of the subclass constructor).

**Arguments**:

- `kind` - `"rotation"` (rotating circular bodies, BC 2008), `"slot_jets"` (slot jets on circular bodies,
  BC 2007), `"wall_jets"` (BC 2007 jets on other walls, `hydrogym.maia.wall_jets`), `"solver"`
  (power coefficient `C_P` returned by the solver in the objective dict, e.g. the structured
  finite-volume surface-wave cases), `"solver_jets"` (jets of the structured finite-volume solver,
  BC 1008: power per jet and cost forms formed per wall face by the solver,
  `MaiaInterface.getActuationPower`) or `None` (no power model; the info keys are NaN).
- `geometry` - for `"wall_jets"`: `"flat"` (jets on flat walls along the lattice axes), `"curve"` (2D
  wall from the case's BC-2007 geometry file, extruded in 3D) or `"sphere"` (object class 3).
- `model_options` - keyword arguments of `hydrogym.maia.wall_jets.WallJetPower` (e.g.
  `wall_distances`).

#### power\_projection

```python
def power_projection() -> float
```

Projection length (2D, cells) or area (3D, cells^2) of the drag coefficient, used for `C_P`.

Default: `referenceLength / dX * zLength / dX` (`zLength = dX` in 2D), as in the force coefficients.

#### drag\_coefficient\_from\_objective

```python
def drag_coefficient_from_objective(
        obj_dict: Optional[Dict]) -> Optional[float]
```

Total drag coefficient of the controlled bodies from the objective dict of `get_reward`.

Subclasses override this; the default returns None (no drag reported).

#### compute\_nondim\_coefficients

```python
def compute_nondim_coefficients(forces: np.ndarray,
                                density: float = 1.0,
                                referenceVelocity: float = 0.1 / np.sqrt(3),
                                projectionLength: float = 20.0) -> np.ndarray
```

Compute non-dimensionalized force coefficients.

**Arguments**:

- `forces` - Force array from the CFD solver.
- `density` - Reference density.
- `referenceVelocity` - Reference velocity.
- `projectionLength` - Reference projection length.
  

**Returns**:

  Non-dimensional force coefficients.

#### convert\_action

```python
def convert_action(action: np.ndarray) -> List
```

Convert RL action to CFD actuation format.

This method should be overridden by subclasses to implement
environment-specific action conversion.

**Arguments**:

- `action` - Action array from the RL agent.
  

**Returns**:

  Action sequence for the CFD solver.

#### get\_reward

```python
def get_reward() -> Tuple[float, Dict]
```

Compute the reward for the current state.

This method should be overridden by subclasses to implement
environment-specific reward computation.

**Returns**:

  Tuple of (reward, objective_dict).

#### check\_complete

```python
def check_complete() -> bool
```

Check if the episode is complete.

**Returns**:

  True once `iter > max_episode_steps` (an episode has `max_episode_steps + 1` steps).

#### close

```python
def close() -> None
```

Close the environment and signal maia to finish.

This sends a finish signal to the maia solver to properly
terminate the MPMD coupling.

#### set\_observation\_action\_spaces

```python
def set_observation_action_spaces() -> None
```

Set up the observation and action spaces for Gymnasium compatibility.

#### configure\_probe\_dimensions

```python
def configure_probe_dimensions() -> None
```

Configure probe dimensions based on simulation dimensionality.

Sets noProbeVars (number of variables per probe) and noProbes (total probes).

#### probe\_variables

```python
def probe_variables() -> Tuple[str, ...]
```

Names of the values m-AIA returns per probe point, in order.

m-AIA returns `m_noVariables + 1` values per point (`LbSolver::callMPMDRoutines`): u, v, rho, p (2D) and
u, v, w, rho, p (3D) for the isothermal solvers. Environments of other solver variants (e.g. thermal)
override this.

#### register\_environment

```python
def register_environment(env_prefix: str, env_class: type) -> None
```

Register an environment class for automatic detection.

**Arguments**:

- `env_prefix` - Environment prefix (e.g., 'Cylinder').
- `env_class` - Environment class to register.

#### from\_hf

```python
def from_hf(environment_name: str,
            hf_repo_id: str = "dynamicslab/HydroGym-environments",
            **kwargs) -> MaiaFlowEnv
```

Factory function to create any MaiaGym environment from Hugging Face Hub.

**Arguments**:

- `environment_name` - Name of environment (e.g., 'Cylinder_2D_Re200').
- `hf_repo_id` - Hugging Face repository ID.
- `**kwargs` - Additional environment configuration parameters.
  

**Returns**:

  Configured environment instance.
  

**Raises**:

- `ValueError` - If environment name format is invalid or type is unknown.
- `ConfigError` - If environment creation fails.
  

**Examples**:

  >>> env = maiaGym.from_hf('Cylinder_2D_Re200')
  >>> env = maiaGym.from_hf('RotaryCylinder_2D_Re1000', obs_loc=custom_loc)
  >>> env = maiaGym.from_hf('Cavity_2D_Re4200')

#### list\_available\_environments

```python
def list_available_environments(
        hf_repo_id: str = "dynamicslab/HydroGym-environments",
        hf_token: Optional[str] = None,
        hf_revision: Optional[str] = None) -> List[str]
```

List all available environments from HF Hub.

**Arguments**:

- `hf_repo_id` - Hugging Face repository ID.
- `hf_token` - Hugging Face access token (private/gated repos; `None` = ambient auth).
- `hf_revision` - Git revision to pin the file listing to.
  

**Returns**:

  List of environment names.

#### list\_registered\_types

```python
def list_registered_types() -> Dict[str, type]
```

List all registered environment types.

**Returns**:

  Dictionary mapping environment types to their classes.

