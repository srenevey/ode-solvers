//! Dense output must contain every grid point up to and including x_end, with accurate values even
//! when dx spans several integration steps.

use ode_solvers::{Dop853, Dopri5, System, Vector1};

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

macro_rules! check_grid {
    ($solver:ident, $t:ty, $x0:expr, $x_end:expr, $n:expr) => {{
        let (x0, x_end, n): ($t, $t, usize) = ($x0, $x_end, $n);
        let dx = (x_end - x0) / n as $t;
        let y0 = Vector1::new(1.0);
        let mut stepper = $solver::new(Decay, x0, x_end, dx, y0, 1.0e-4, 1.0e-6);
        stepper.integrate().unwrap();

        let case = format!(
            "{} {} [{x0}, {x_end}] n={n}",
            stringify!($solver),
            stringify!($t)
        );
        let x_last = *stepper.x_out().last().unwrap();
        let tol = 10.0 * <$t>::EPSILON * x0.abs().max(x_end.abs());
        assert_eq!(stepper.x_out().len(), n + 1, "{case}: x_last={x_last}");
        assert!((x_last - x_end).abs() <= tol, "{case}: x_last={x_last}");
    }};
}

macro_rules! check_intervals {
    ($solver:ident, $t:ty, $points:expr) => {
        for n in $points {
            for x_end in [0.3, 0.7, 1.0, 2.5, 7.0, 13.0, 50.0, 333.0] {
                check_grid!($solver, $t, 0.0, x_end, n);
            }
            check_grid!($solver, $t, 0.0, -1.0, n);
        }
    };
}

#[test]
fn dopri5_f32_reaches_x_end() {
    check_intervals!(Dopri5, f32, [10, 100, 1000, 10_000, 100_000]);
}

#[test]
fn dop853_f32_reaches_x_end() {
    check_intervals!(Dop853, f32, [10, 100, 1000, 10_000, 100_000]);
}

#[test]
fn dopri5_f64_reaches_x_end() {
    check_intervals!(Dopri5, f64, [10, 100, 1000, 10_000, 30_000, 100_000]);
}

#[test]
fn dop853_f64_reaches_x_end() {
    check_intervals!(Dop853, f64, [10, 100, 1000, 10_000, 30_000, 100_000]);
}

#[test]
fn nonzero_start_reaches_x_end() {
    check_grid!(Dopri5, f32, 1000.0, 1001.0, 10);
    check_grid!(Dop853, f32, 1000.0, 1001.0, 10);
    check_grid!(Dopri5, f64, 1000.0, 1001.0, 100_000);
    check_grid!(Dop853, f64, 1000.0, 1001.0, 100_000);
}

macro_rules! check_values {
    ($solver:ident) => {
        for x_end in [5.0_f64, -5.0] {
            for n in [1, 2, 5, 500] {
                let dx = x_end / n as f64;
                let y0 = Vector1::new(1.0);
                let mut stepper = $solver::new(Decay, 0.0, x_end, dx, y0, 1.0e-8, 1.0e-8);
                stepper.integrate().unwrap();

                assert_eq!(stepper.x_out().len(), n + 1);
                for (x, y) in stepper.x_out().iter().zip(stepper.y_out()) {
                    let exact = (-x).exp();
                    assert!(
                        (y[0] - exact).abs() < 1.0e-7 * exact.max(1.0),
                        "x_end={x_end} dx={dx}: y({x}) = {}, expected {exact}",
                        y[0]
                    );
                }
            }
        }
    };
}

#[test]
fn dopri5_values_match_exact_solution() {
    check_values!(Dopri5);
}

#[test]
fn dop853_values_match_exact_solution() {
    check_values!(Dop853);
}

macro_rules! check_direction {
    ($solver:ident) => {
        for (x0, x_end) in [
            (-10.0_f64, 0.0),
            (-5.0, -1.0),
            (-1.0, 1.0),
            (1.0, 0.0),
            (5.0, 1.0),
            (1.0, -1.0),
        ] {
            for n in [1, 10, 500] {
                // The points move towards x_end whatever the sign of dx
                for dx in [(x_end - x0) / n as f64, (x0 - x_end) / n as f64] {
                    let y0 = Vector1::new(1.0);
                    let mut stepper = $solver::new(Decay, x0, x_end, dx, y0, 1.0e-8, 1.0e-8);
                    stepper.integrate().unwrap();

                    let case = format!("[{x0}, {x_end}] dx={dx}");
                    let x_out = stepper.x_out();
                    assert_eq!(x_out.len(), n + 1, "{case}");
                    assert_eq!(x_out[0], x0, "{case}");
                    assert!((x_out[n] - x_end).abs() < 1.0e-12, "{case}");
                    for (x, y) in x_out.iter().zip(stepper.y_out()) {
                        let exact = (x0 - x).exp();
                        assert!(
                            (y[0] - exact).abs() < 1.0e-7 * exact.max(1.0),
                            "{case}: y({x}) = {}, expected {exact}",
                            y[0]
                        );
                    }
                }
            }
        }
    };
}

#[test]
fn dopri5_integrates_in_any_direction() {
    check_direction!(Dopri5);
}

#[test]
fn dop853_integrates_in_any_direction() {
    check_direction!(Dop853);
}
