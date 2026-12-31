//! `solout` must be called with matching values of x and y at every point of the output but the
//! initial one, and the integration must stop at the first point for which it returns true.

use ode_solvers::{Dop853, Dopri5, OutputType, Rk4, System, Vector2};

const G: f64 = 9.81;

type State = Vector2<f64>;
type Points = Vec<(f64, State)>;

/// Ball thrown upward from the ground at x = 0. Stops when it is at or below `floor`.
struct Ball<'a> {
    floor: f64,
    calls: &'a mut Points,
}

impl System<f64, State> for Ball<'_> {
    fn system(&self, _x: f64, y: &State, dy: &mut State) {
        dy[0] = y[1];
        dy[1] = -G;
    }

    fn solout(&mut self, x: f64, y: &State, _dy: &State) -> bool {
        self.calls.push((x, *y));
        y[0] <= self.floor
    }
}

fn exact(x: f64) -> State {
    State::new(10.0 * x - 0.5 * G * x * x, 10.0 - G * x)
}

/// Checks the calls to `solout` against the output and the exact solution. Returns the output.
fn check(case: &str, floor: f64, solve: impl Fn(Ball) -> Points) -> Points {
    let mut calls = Vec::new();
    let output = solve(Ball {
        floor,
        calls: &mut calls,
    });

    assert_eq!(calls, output[1..], "{case}: calls differ from the output");
    for (x, y) in &output {
        assert!((y - exact(*x)).norm() < 1.0e-8, "{case}: y({x}) = {y}");
    }
    let (last, before) = output[1..].split_last().unwrap();
    assert!(last.1[0] <= floor, "{case}: stopped before the event");
    assert!(
        before.iter().all(|(_, y)| y[0] > floor),
        "{case}: continued after the event"
    );
    output
}

// Dopri5 and Dop853 share no trait, so running them is the only part that needs a macro.
macro_rules! solve {
    ($solver:ident, $x0:expr, $x_end:expr, $dx:expr, $out_type:expr) => {
        |ball| {
            let mut stepper = $solver::new(ball, $x0, $x_end, $dx, exact($x0), 1.0e-10, 1.0e-10);
            stepper.set_output($out_type);
            stepper.integrate().unwrap();
            let (x, y) = stepper.results().get();
            x.iter().copied().zip(y.iter().copied()).collect()
        }
    };
}

/// Checks that the output is the grid up to the first point after the event at `x_event`.
fn check_dense(case: &str, x0: f64, x_event: f64, dx: f64, output: &Points) {
    let n = ((x_event - x0).abs() / dx).ceil() as usize;
    assert_eq!(output.len(), n + 1, "{case}");
    assert!((output[n].0 - x_event).abs() <= dx, "{case}");
}

#[test]
fn dense_output_stops_at_first_point_after_event() {
    // The ball is at -5 at x = -0.4117... and x = 2.4504...
    let root = (100.0 + 10.0 * G).sqrt();
    for (x0, x_end, x_event) in [
        (0.0, 20.0, (10.0 + root) / G),
        (0.0, -20.0, (10.0 - root) / G),
    ] {
        // From many output points per integration step to several integration steps per point
        for dx in [0.001, 0.01, 0.1, 1.0, 5.0] {
            let case = format!("Dopri5 x_end={x_end} dx={dx}");
            let output = check(
                &case,
                -5.0,
                solve!(Dopri5, x0, x_end, dx, OutputType::Dense),
            );
            check_dense(&case, x0, x_event, dx, &output);

            let case = format!("Dop853 x_end={x_end} dx={dx}");
            let output = check(
                &case,
                -5.0,
                solve!(Dop853, x0, x_end, dx, OutputType::Dense),
            );
            check_dense(&case, x0, x_event, dx, &output);
        }
    }
}

#[test]
fn sparse_output_stops_at_first_step_after_event() {
    check(
        "Dopri5",
        -5.0,
        solve!(Dopri5, 0.0, 20.0, 0.1, OutputType::Sparse),
    );
    check(
        "Dop853",
        -5.0,
        solve!(Dop853, 0.0, 20.0, 0.1, OutputType::Sparse),
    );
}

#[test]
fn rk4_stops_at_first_step_after_event() {
    check("Rk4", -5.0, |ball| {
        let mut stepper = Rk4::new(ball, 0.0, exact(0.0), 20.0, 0.01);
        stepper.integrate().unwrap();
        let (x, y) = stepper.results().get();
        x.iter().copied().zip(y.iter().copied()).collect()
    });
}

/// The ball starts on the ground, which must not stop the integration.
#[test]
fn initial_point_is_not_checked() {
    let output = check(
        "Dopri5",
        0.0,
        solve!(Dopri5, 0.0, 20.0, 0.01, OutputType::Dense),
    );
    check_dense("Dopri5", 0.0, 20.0 / G, 0.01, &output);
    let output = check(
        "Dop853",
        0.0,
        solve!(Dop853, 0.0, 20.0, 0.01, OutputType::Dense),
    );
    check_dense("Dop853", 0.0, 20.0 / G, 0.01, &output);
}
