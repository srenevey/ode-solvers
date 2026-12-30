# Ode-solvers

Ode-solvers is a collection of numerical methods to solve ordinary differential equations (ODEs) in Rust. It provides a fixed-step Runge-Kutta method and two adaptive Dormand-Prince methods with dense output and stiffness detection.

## Installation

Add the following dependency to your project's `Cargo.toml` file:

```toml
[dependencies]
ode_solvers = "0.6.3"
```

## A first example

This program solves \\(\dot{y} = -y\\) with \\(y(0) = 1\\), whose exact solution is \\(y(t) = e^{-t}\\):

```rust
use ode_solvers::*;

type State = Vector1<f64>;

struct Decay;

impl System<f64, State> for Decay {
    fn system(&self, _t: f64, y: &State, dy: &mut State) {
        dy[0] = -y[0];
    }
}

fn main() {
    // Integrate from t = 0 to t = 5 and return the solution every 1.0
    let y0 = State::new(1.0);
    let mut stepper = Dopri5::new(Decay, 0.0, 5.0, 1.0, y0, 1.0e-6, 1.0e-6);

    match stepper.integrate() {
        Ok(_) => {
            for (t, y) in stepper.x_out().iter().zip(stepper.y_out()) {
                println!("{t:.1} {:.6}", y[0]);
            }
        }
        Err(e) => println!("An error occurred: {e}"),
    }
#     assert_eq!(stepper.x_out().len(), 6);
}
```

It prints

```text
0.0 1.000000
1.0 0.367880
2.0 0.135335
3.0 0.049787
4.0 0.018316
5.0 0.006738
```

## Where to go next

- The user guide starts with [defining a system](guide/defining_a_system.md) and covers each step of the program above in more detail.
- [Kepler orbit](examples/kepler_orbit.md) and [Three-body problem](examples/three_body_problem.md) work through two complete problems.
- The [examples directory](https://github.com/srenevey/ode-solvers/tree/main/examples) of the repository contains more programs, including the [Lorenz attractor](https://github.com/srenevey/ode-solvers/blob/main/examples/lorenz.rs), a [stiff chemical reaction](https://github.com/srenevey/ode-solvers/blob/main/examples/chemical_reaction.rs), and a [bouncing ball](https://github.com/srenevey/ode-solvers/blob/main/examples/bouncing_ball.rs).
- The [API documentation](https://docs.rs/ode_solvers) describes every type and method.
