# Earlier simulation and discovery work

This folder preserves the Rust crates, older guide and exploratory notes. See the [active project](../README.md) for current claims, [paper audit](../docs/paper-check.md) for limitations of the older work, and [review #3](https://github.com/Hendler/threebody/issues/3) for the reason for this split.

Run `cargo test --workspace --locked` or `cargo run -p threebody-cli -- --help` from the repository root. The root workspace manifest and lockfile preserve these commands. The library paths now start with `archive/`. Historical notes describe earlier revisions.

## Electromagnetic model change

Select `heaviside` to evaluate fields for instantaneously uniform motion. The old `darwin`, `darwin_like` and `finite_c` inputs still parse. Output uses the new name. `EmModel::Darwin` is a deprecated constant. This approximation omits source acceleration, radiation and the conservative structure of the Darwin Lagrangian. Strong velocities and numerical softening further limit its validity.

This corrects a numerical inconsistency. The Heaviside field now uses the same coupling in the electric and magnetic terms, with magnetic factor `k_e/c²`. Older runs with `mu_0/(4π) != k_e/c²` can give different trajectories. The default quasistatic model still takes an independent `mu_0`. The historical `darwin_like` discovery features are a separate regression basis.
