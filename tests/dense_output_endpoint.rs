//! Dense output must contain every grid point up to and including x_end, with accurate values even
//! when dx spans several integration steps, in any direction of integration.

use num_traits::Float;
use ode_solvers::{Dop853, Dopri5, System, Vector1};
use std::fmt::Display;

struct Decay;

impl System<f32, Vector1<f32>> for Decay {
    fn system(&self, _x: f32, y: &Vector1<f32>, dy: &mut Vector1<f32>) {
        dy[0] = -y[0];
    }
}

impl System<f64, Vector1<f64>> for Decay {
    fn system(&self, _x: f64, y: &Vector1<f64>, dy: &mut Vector1<f64>) {
        dy[0] = -y[0];
    }
}

// Dopri5 and Dop853 share no trait, so running them is the only part that needs a macro.
macro_rules! solve {
    ($solver:ident, $x0:expr, $x_end:expr, $dx:expr, $rtol:expr, $atol:expr) => {{
        let y0 = Vector1::new(1.0);
        let mut stepper = $solver::new(Decay, $x0, $x_end, $dx, y0, $rtol, $atol);
        stepper.integrate().unwrap();
        (stepper.x_out().clone(), stepper.y_out().clone())
    }};
}

/// Checks the number of output points and the last one. `solve` takes x0, x_end and dx.
fn check_grid<T: Float + Display>(x0: T, x_end: T, n: usize, solve: impl Fn(T, T, T) -> Vec<T>) {
    let dx = (x_end - x0) / T::from(n).unwrap();
    let x_out = solve(x0, x_end, dx);

    let x_last = x_out[x_out.len() - 1];
    let case = format!("[{x0}, {x_end}] n={n}: x_last={x_last}");
    let tol = T::from(10.0).unwrap() * T::epsilon() * x0.abs().max(x_end.abs());
    assert_eq!(x_out.len(), n + 1, "{case}");
    assert!((x_last - x_end).abs() <= tol, "{case}");
}

fn check_grids<T: Float + Display>(points: &[usize], solve: impl Fn(T, T, T) -> Vec<T>) {
    for &n in points {
        for x_end in [0.3, 0.7, 1.0, 2.5, 7.0, 13.0, 50.0, 333.0, -1.0] {
            check_grid(T::zero(), T::from(x_end).unwrap(), n, &solve);
        }
    }
}

/// Compares every output point with the exact solution. `solve` takes x0, x_end and dx.
fn check_values(
    intervals: &[(f64, f64)],
    solve: impl Fn(f64, f64, f64) -> (Vec<f64>, Vec<Vector1<f64>>),
) {
    for &(x0, x_end) in intervals {
        for n in [1, 2, 5, 10, 500] {
            // The points move towards x_end whatever the sign of dx
            for dx in [(x_end - x0) / n as f64, (x0 - x_end) / n as f64] {
                let (x_out, y_out) = solve(x0, x_end, dx);

                let case = format!("[{x0}, {x_end}] dx={dx}");
                assert_eq!(x_out.len(), n + 1, "{case}");
                assert_eq!(x_out[0], x0, "{case}");
                assert!((x_out[n] - x_end).abs() < 1.0e-12, "{case}");
                for (x, y) in x_out.iter().zip(&y_out) {
                    let y = y[0];
                    let exact = (x0 - x).exp();
                    assert!(
                        (y - exact).abs() < 1.0e-7 * exact.max(1.0),
                        "{case}: y({x}) = {y}, expected {exact}"
                    );
                }
            }
        }
    }
}

const FROM_ZERO: [(f64, f64); 2] = [(0.0, 5.0), (0.0, -5.0)];
const ANY_DIRECTION: [(f64, f64); 6] = [
    (-10.0, 0.0),
    (-5.0, -1.0),
    (-1.0, 1.0),
    (1.0, 0.0),
    (5.0, 1.0),
    (1.0, -1.0),
];

#[test]
fn dopri5_f32_reaches_x_end() {
    check_grids::<f32>(&[10, 100, 1000, 10_000, 100_000], |x0, x_end, dx| {
        solve!(Dopri5, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
}

#[test]
fn dop853_f32_reaches_x_end() {
    check_grids::<f32>(&[10, 100, 1000, 10_000, 100_000], |x0, x_end, dx| {
        solve!(Dop853, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
}

#[test]
fn dopri5_f64_reaches_x_end() {
    check_grids::<f64>(
        &[10, 100, 1000, 10_000, 30_000, 100_000],
        |x0, x_end, dx| solve!(Dopri5, x0, x_end, dx, 1.0e-4, 1.0e-6).0,
    );
}

#[test]
fn dop853_f64_reaches_x_end() {
    check_grids::<f64>(
        &[10, 100, 1000, 10_000, 30_000, 100_000],
        |x0, x_end, dx| solve!(Dop853, x0, x_end, dx, 1.0e-4, 1.0e-6).0,
    );
}

#[test]
fn nonzero_start_reaches_x_end() {
    check_grid::<f32>(1000.0, 1001.0, 10, |x0, x_end, dx| {
        solve!(Dopri5, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
    check_grid::<f32>(1000.0, 1001.0, 10, |x0, x_end, dx| {
        solve!(Dop853, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
    check_grid::<f64>(1000.0, 1001.0, 100_000, |x0, x_end, dx| {
        solve!(Dopri5, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
    check_grid::<f64>(1000.0, 1001.0, 100_000, |x0, x_end, dx| {
        solve!(Dop853, x0, x_end, dx, 1.0e-4, 1.0e-6).0
    });
}

#[test]
fn dopri5_values_match_exact_solution() {
    check_values(&FROM_ZERO, |x0, x_end, dx| {
        solve!(Dopri5, x0, x_end, dx, 1.0e-8, 1.0e-8)
    });
}

#[test]
fn dop853_values_match_exact_solution() {
    check_values(&FROM_ZERO, |x0, x_end, dx| {
        solve!(Dop853, x0, x_end, dx, 1.0e-8, 1.0e-8)
    });
}

#[test]
fn dopri5_integrates_in_any_direction() {
    check_values(&ANY_DIRECTION, |x0, x_end, dx| {
        solve!(Dopri5, x0, x_end, dx, 1.0e-8, 1.0e-8)
    });
}

#[test]
fn dop853_integrates_in_any_direction() {
    check_values(&ANY_DIRECTION, |x0, x_end, dx| {
        solve!(Dop853, x0, x_end, dx, 1.0e-8, 1.0e-8)
    });
}
