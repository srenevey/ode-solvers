//! # ODEs Solvers
//! `ode-solvers` is a collection of numerical methods to solve ordinary differential equations (ODEs).

// Re-export from external crate
pub use crate::na::{
    DVector, OVector, SVector, Vector1, Vector2, Vector3, Vector4, Vector5, Vector6,
};
use nalgebra as na;

// Declare modules
pub mod butcher_tableau;
mod constants;
pub mod continuous_output_model;
pub mod controller;
pub mod dop853;
pub mod dop_shared;
pub mod dopri5;
pub mod rk4;

pub use dop853::Dop853;
pub use dopri5::Dopri5;
pub use rk4::Rk4;

pub use dop_shared::OutputType;
pub use dop_shared::System;

// Compile the code snippets of the book when running `cargo test`
#[cfg(doctest)]
mod book {
    #[doc = include_str!("../book/src/index.md")]
    struct Index;
    #[doc = include_str!("../book/src/guide/defining_a_system.md")]
    struct DefiningASystem;
    #[doc = include_str!("../book/src/guide/choosing_a_method.md")]
    struct ChoosingAMethod;
    #[doc = include_str!("../book/src/guide/integrating.md")]
    struct Integrating;
    #[doc = include_str!("../book/src/guide/stopping_early.md")]
    struct StoppingEarly;
    #[doc = include_str!("../book/src/guide/continuous_output.md")]
    struct ContinuousOutput;
    #[doc = include_str!("../book/src/examples/kepler_orbit.md")]
    struct KeplerOrbit;
    #[doc = include_str!("../book/src/examples/three_body_problem.md")]
    struct ThreeBodyProblem;
}
