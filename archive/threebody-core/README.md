# threebody-core

Core library for three-body simulation with gravity and configurable EM (`quasistatic` by default, optional constant-velocity `heaviside` field).

**Quick example**
```rust,no_run
use threebody_core::config::Config;
use threebody_core::integrators::leapfrog::Leapfrog;
use threebody_core::math::vec3::Vec3;
use threebody_core::sim::{simulate, SimOptions};
use threebody_core::state::{Body, State, System};

let bodies = [Body::new(1.0, 0.0), Body::new(1.0, 0.0), Body::new(0.0, 0.0)];
let pos = [Vec3::new(-0.5, 0.0, 0.0), Vec3::new(0.5, 0.0, 0.0), Vec3::zero()];
let vel = [Vec3::zero(); 3];
let system = System::new(bodies, State::new(pos, vel));
let cfg = Config::default();
let integrator = Leapfrog;
let options = SimOptions { steps: 10, dt: 0.01 };

let result = simulate(system, &cfg, &integrator, None, options);
println!("steps={}", result.steps.len());
```

**Key modules**
- `config`: model parameters and integrator choices.
- `forces`: gravity and EM models.
- `integrators`: leapfrog, RK45, Boris.
- `sim`: simulation driver, adaptive RK45 truth mode, and encounter policy.
- `output`: CSV writer (includes per-step `dt`) and JSON sidecar with config, header hash, warnings, last regime, dt stats, and the initial state snapshot.

`Config.constants.c` and `Config.em_model` control the finite-`c` EM path. `em_model="heaviside"` is still approximate and does not add radiation or full retarded fields.

The old `darwin` input is an alias for `heaviside`. This field uses magnetic coupling `k_e/c²` regardless of `mu_0`. It omits source acceleration and radiation. See the [migration notes](../README.md).
