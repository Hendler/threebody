use serde::{Deserialize, Serialize};

fn default_light_speed() -> f64 {
    10.0
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Constants {
    pub g: f64,
    pub k_e: f64,
    pub mu_0: f64,
    #[serde(default = "default_light_speed")]
    pub c: f64,
}

impl Default for Constants {
    fn default() -> Self {
        Self {
            g: 1.0,
            k_e: 1.0,
            mu_0: 1.0,
            c: default_light_speed(),
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq, Eq, Default)]
#[serde(rename_all = "snake_case")]
pub enum EmModel {
    #[default]
    Quasistatic,
    /// Uniform-motion fields evaluated at instantaneous source velocities.
    #[serde(alias = "darwin", alias = "darwin_like", alias = "finite_c")]
    Heaviside,
}

impl EmModel {
    /// Retain source compatibility with the old spelling.
    #[allow(non_upper_case_globals)]
    #[deprecated(note = "Use Heaviside. This model omits induction from source acceleration.")]
    pub const Darwin: Self = Self::Heaviside;

    /// The Heaviside E and B fields share a single coupling and speed.
    pub(crate) fn magnetic_factor(self, k_e: f64, mu_0: f64, c: f64) -> f64 {
        match self {
            Self::Quasistatic => mu_0 / (4.0 * std::f64::consts::PI),
            Self::Heaviside => k_e / c / c,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum IntegratorKind {
    Leapfrog,
    Rk45,
    Boris,
    ImplicitMidpoint,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct IntegratorConfig {
    pub kind: IntegratorKind,
    pub dt: f64,
    pub rtol: f64,
    pub atol: f64,
    pub dt_min: f64,
    pub dt_max: f64,
    pub adaptive: bool,
    pub max_rejects: usize,
    pub safety: f64,
    pub implicit_max_iters: usize,
    pub implicit_tol: f64,
}

impl Default for IntegratorConfig {
    fn default() -> Self {
        Self {
            kind: IntegratorKind::Rk45,
            dt: 0.01,
            rtol: 1e-9,
            atol: 1e-12,
            dt_min: 1e-6,
            dt_max: 0.1,
            adaptive: true,
            max_rejects: 8,
            safety: 0.9,
            implicit_max_iters: 20,
            implicit_tol: 1e-12,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct OutputConfig {
    pub include_fields: bool,
    pub include_potentials: bool,
    pub include_diagnostics: bool,
}

impl Default for OutputConfig {
    fn default() -> Self {
        Self {
            include_fields: true,
            include_potentials: true,
            include_diagnostics: true,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub enum CloseEncounterAction {
    Soften,
    SwitchIntegrator,
    StopAndReport,
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct CloseEncounterConfig {
    pub r_min: f64,
    pub action: CloseEncounterAction,
    pub softening: f64,
    pub switch_integrator: Option<IntegratorKind>,
    /// If true, apply a smooth ramp toward `softening` as `min_pair_dist` falls below `r_min`
    /// (instead of an abrupt jump). The ramp is monotone: softening never decreases during a run.
    #[serde(default)]
    pub softening_smooth: bool,
    /// Maximum number of internal substeps to take when close-encounter conditions are met.
    /// Set to 1 to disable substepping (default).
    #[serde(default = "default_close_encounter_substeps_max")]
    pub substeps_max: usize,
    /// Distance threshold for substepping. If <= 0, falls back to `r_min`.
    #[serde(default)]
    pub substep_r_min: f64,
    /// CFL-like threshold for substepping: if `dt_ratio > substep_dt_ratio_max`, increase substeps.
    /// Set to 0 to disable this trigger.
    #[serde(default)]
    pub substep_dt_ratio_max: f64,
}

fn default_close_encounter_substeps_max() -> usize {
    1
}

impl Default for CloseEncounterConfig {
    fn default() -> Self {
        Self {
            r_min: 0.0,
            action: CloseEncounterAction::StopAndReport,
            softening: 0.0,
            switch_integrator: None,
            softening_smooth: false,
            substeps_max: default_close_encounter_substeps_max(),
            substep_r_min: 0.0,
            substep_dt_ratio_max: 0.0,
        }
    }
}

#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct Config {
    pub constants: Constants,
    pub integrator: IntegratorConfig,
    pub softening: f64,
    pub enable_gravity: bool,
    pub enable_em: bool,
    #[serde(default)]
    pub em_model: EmModel,
    pub output: OutputConfig,
    pub close_encounter: CloseEncounterConfig,
    pub allow_leapfrog_with_em: bool,
}

impl Default for Config {
    fn default() -> Self {
        Self {
            constants: Constants::default(),
            integrator: IntegratorConfig::default(),
            softening: 0.0,
            enable_gravity: true,
            enable_em: false,
            em_model: EmModel::default(),
            output: OutputConfig::default(),
            close_encounter: CloseEncounterConfig::default(),
            allow_leapfrog_with_em: false,
        }
    }
}

impl Config {
    pub fn validate(&self) -> Result<(), String> {
        if !self.constants.g.is_finite()
            || !self.constants.k_e.is_finite()
            || !self.constants.mu_0.is_finite()
            || !self.constants.c.is_finite()
        {
            return Err("constants must be finite".to_string());
        }
        if self.constants.c <= 0.0 {
            return Err("constants.c must be > 0".to_string());
        }
        if self.enable_em && self.em_model == EmModel::Heaviside
            && !(self.constants.k_e / self.constants.c / self.constants.c).is_finite()
        {
            return Err("Heaviside k_e / c² must be finite".to_string());
        }
        if self.softening < 0.0 {
            return Err("softening must be >= 0".to_string());
        }
        if self.integrator.dt <= 0.0 {
            return Err("dt must be > 0".to_string());
        }
        if self.integrator.dt_min <= 0.0 || self.integrator.dt_max <= 0.0 {
            return Err("dt_min and dt_max must be > 0".to_string());
        }
        if self.integrator.dt_min > self.integrator.dt_max {
            return Err("dt_min must be <= dt_max".to_string());
        }
        if self.integrator.rtol < 0.0 || self.integrator.atol < 0.0 {
            return Err("tolerances must be >= 0".to_string());
        }
        if !(0.0..=1.0).contains(&self.integrator.safety) {
            return Err("safety must be within [0,1]".to_string());
        }
        if self.integrator.implicit_max_iters == 0 {
            return Err("implicit_max_iters must be >= 1".to_string());
        }
        if self.integrator.implicit_tol <= 0.0 {
            return Err("implicit_tol must be > 0".to_string());
        }
        if self.close_encounter.r_min < 0.0 {
            return Err("close_encounter.r_min must be >= 0".to_string());
        }
        if self.close_encounter.softening < 0.0 {
            return Err("close_encounter.softening must be >= 0".to_string());
        }
        if self.close_encounter.substeps_max == 0 {
            return Err("close_encounter.substeps_max must be >= 1".to_string());
        }
        if self.close_encounter.substep_r_min < 0.0 {
            return Err("close_encounter.substep_r_min must be >= 0".to_string());
        }
        if self.close_encounter.substep_dt_ratio_max < 0.0 {
            return Err("close_encounter.substep_dt_ratio_max must be >= 0".to_string());
        }
        if self.enable_em
            && matches!(self.em_model, EmModel::Heaviside)
            && matches!(self.integrator.kind, IntegratorKind::Boris)
        {
            return Err(
                "integrator=boris is not supported with em_model=heaviside; use rk45, leapfrog, or implicit_midpoint"
                    .to_string(),
            );
        }
        Ok(())
    }

    pub fn warnings(&self) -> Vec<String> {
        let mut warnings = Vec::new();
        if self.enable_em && self.em_model == EmModel::Heaviside {
            warnings.push("Heaviside assumes uniform source motion. Magnetic coupling is k_e/c² and ignores mu_0. Accelerating sources can violate conservation.".to_string());
        }
        if self.enable_em
            && matches!(self.integrator.kind, IntegratorKind::Leapfrog)
            && !self.allow_leapfrog_with_em
        {
            let msg = match self.em_model {
                EmModel::Quasistatic => {
                    "leapfrog with EM enabled may violate structure; consider Boris or RK45"
                }
                EmModel::Heaviside => {
                    "leapfrog with Heaviside EM enabled may violate structure; consider RK45 or implicit_midpoint"
                }
            };
            warnings.push(msg.to_string());
        }
        warnings
    }
}

#[cfg(test)]
mod tests {
    use super::{
        CloseEncounterConfig, Config, Constants, EmModel, IntegratorConfig, IntegratorKind,
        OutputConfig, default_light_speed,
    };
    use serde_json;

    #[test]
    fn old_em_names_have_one_canonical_spelling() {
        for name in ["heaviside", "darwin", "darwin_like", "finite_c"] {
            let m: EmModel = serde_json::from_value(serde_json::json!(name)).unwrap();
            assert_eq!(m, EmModel::Heaviside);
            assert_eq!(serde_json::to_value(m).unwrap(), "heaviside");
        }
        let c = Constants::default();
        assert_eq!(c.mu_0, 1.0); // Keep the legacy quasistatic default.
        assert_eq!(EmModel::Heaviside.magnetic_factor(c.k_e, c.mu_0, c.c), c.k_e / c.c.powi(2));
    }

    #[test]
    fn json_roundtrip() {
        let cfg = Config::default();
        let json = serde_json::to_string(&cfg).unwrap();
        let decoded: Config = serde_json::from_str(&json).unwrap();
        assert_eq!(cfg, decoded);
    }

    #[test]
    fn defaults_are_valid() {
        let cfg = Config::default();
        assert!(cfg.validate().is_ok());
    }

    #[test]
    fn invalid_configs_are_rejected() {
        let mut cfg = Config {
            constants: Constants::default(),
            integrator: IntegratorConfig {
                kind: IntegratorKind::Rk45,
                dt: -1.0,
                ..IntegratorConfig::default()
            },
            softening: -0.1,
            enable_gravity: true,
            enable_em: false,
            em_model: EmModel::default(),
            output: OutputConfig::default(),
            close_encounter: CloseEncounterConfig::default(),
            allow_leapfrog_with_em: false,
        };
        assert!(cfg.validate().is_err());

        cfg.integrator.dt = 0.1;
        cfg.softening = 0.0;
        cfg.integrator.dt_min = 1.0;
        cfg.integrator.dt_max = 0.5;
        assert!(cfg.validate().is_err());
    }

    #[test]
    fn warnings_for_leapfrog_em() {
        let mut cfg = Config::default();
        cfg.enable_em = true;
        cfg.integrator.kind = IntegratorKind::Leapfrog;
        cfg.allow_leapfrog_with_em = false;
        let warnings = cfg.warnings();
        assert!(!warnings.is_empty());
    }

    #[test]
    fn legacy_config_defaults_new_em_fields() {
        let json = r#"{
          "constants": { "g": 1.0, "k_e": 2.0, "mu_0": 3.0 },
          "integrator": {
            "kind": "Rk45",
            "dt": 0.01,
            "rtol": 1e-9,
            "atol": 1e-12,
            "dt_min": 1e-6,
            "dt_max": 0.1,
            "adaptive": true,
            "max_rejects": 8,
            "safety": 0.9,
            "implicit_max_iters": 20,
            "implicit_tol": 1e-12
          },
          "softening": 0.0,
          "enable_gravity": true,
          "enable_em": false,
          "output": {
            "include_fields": true,
            "include_potentials": true,
            "include_diagnostics": true
          },
          "close_encounter": {
            "r_min": 0.0,
            "action": "StopAndReport",
            "softening": 0.0
          },
          "allow_leapfrog_with_em": false
        }"#;
        let cfg: Config = serde_json::from_str(json).unwrap();
        assert_eq!(cfg.constants.c, default_light_speed());
        assert_eq!(cfg.em_model, EmModel::Quasistatic);
    }

    #[test]
    fn boris_is_rejected_for_heaviside_em() {
        let mut cfg = Config::default();
        cfg.enable_em = true;
        cfg.em_model = EmModel::Heaviside;
        cfg.integrator.kind = IntegratorKind::Boris;
        assert!(cfg.validate().is_err());
    }
}
