# Stopping early

The `solout` method of the `System<T, V>` trait stops the integration as soon as it returns `true`. By default, it always returns `false`.

For instance, the following program drops a ball from 10 m and stops when it reaches the ground:

```rust
use ode_solvers::*;

type State = Vector2<f64>; // height and velocity

struct FallingBall;

impl System<f64, State> for FallingBall {
    fn system(&self, _t: f64, y: &State, dy: &mut State) {
        dy[0] = y[1];
        dy[1] = -9.81;
    }

    fn solout(&mut self, _t: f64, y: &State, _dy: &State) -> bool {
        y[0] <= 0.0
    }
}

fn main() {
    let y0 = State::new(10.0, 0.0);
    let mut stepper = Dopri5::new(FallingBall, 0.0, 10.0, 0.01, y0, 1.0e-6, 1.0e-6);
    stepper.integrate().unwrap();

    let t = stepper.x_out().last().unwrap();
    println!("The ball hits the ground at t = {t:.2} s");
#     assert_eq!(format!("{t:.2}"), "1.43");
}
```

It prints `The ball hits the ground at t = 1.43 s`. The exact value is 1.4278 s.

## Where the integration stops

`solout` doesn't locate the event exactly: the integration stops at the first point checked after it, which is also the last point of the results. With the dense output of `Dopri5` and `Dop853`, `solout` is called at every output point, so `dx` sets how close to the event the integration stops. Otherwise, it is called after every integration step.

With the sparse and continuous outputs, a step of an adaptive method can be large and end well past the event. If that matters, use the dense output or limit the step size with the `h_max` argument of `from_param`.

The initial point is not checked, so an integration can start from a state for which the condition is already true.

> In version 0.6.3 and earlier, the dense output of `Dop853` only checks the condition once per integration step, so the results can contain points past the event. With the dense output of `Dopri5`, the `x` passed to `solout` is one `dx` ahead of `y`, and the initial point is checked.

The [bouncing ball](https://github.com/srenevey/ode-solvers/blob/main/examples/bouncing_ball.rs) example shows how to restart the integration after each event and combine the results.
