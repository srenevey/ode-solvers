# Integrating and output

## Running the integration

The system is integrated by calling `integrate`:

```rust
# use ode_solvers::*;
# struct Ode;
# impl System<f64, Vector1<f64>> for Ode {
#     fn system(&self, _x: f64, y: &Vector1<f64>, dy: &mut Vector1<f64>) {
#         dy[0] = -y[0];
#     }
# }
# let (system, x0, x_end, dx) = (Ode, 0.0, 5.0, 0.1);
# let (y0, rtol, atol) = (Vector1::new(1.0), 1.0e-6, 1.0e-6);
# let mut stepper = Dopri5::new(system, x0, x_end, dx, y0, rtol, atol);
match stepper.integrate() {
    Ok(stats) => println!("{stats}"),
    Err(e) => println!("An error occurred: {e}"),
}
```

On success, it returns a `Stats` structure containing the number of function evaluations and the number of accepted and rejected steps. Otherwise, it returns one of these errors:

| `IntegrationError`   | Meaning                                                       |
| -------------------- | ------------------------------------------------------------- |
| `MaxNumStepReached`  | The maximum number of steps (100,000 by default) was reached  |
| `StepSizeUnderflow`  | The step size became too small to make progress               |
| `StiffnessDetected`  | The problem seems to have become stiff                        |

`Rk4` never returns an error.

## Retrieving the results

The values of the independent variable and the corresponding states are retrieved with

```rust
# use ode_solvers::*;
# struct Ode;
# impl System<f64, Vector1<f64>> for Ode {
#     fn system(&self, _x: f64, y: &Vector1<f64>, dy: &mut Vector1<f64>) {
#         dy[0] = -y[0];
#     }
# }
# let (system, x0, x_end, dx) = (Ode, 0.0, 5.0, 0.1);
# let (y0, rtol, atol) = (Vector1::new(1.0), 1.0e-6, 1.0e-6);
# let mut stepper = Dopri5::new(system, x0, x_end, dx, y0, rtol, atol);
# stepper.integrate().unwrap();
let x_out = stepper.x_out();
let y_out = stepper.y_out();
# assert_eq!(x_out.len(), y_out.len());
```

## Dense and sparse output

By default, `Dopri5` and `Dop853` return the solution every `dx` (dense output). If the integration interval isn't a multiple of `dx`, the last point returned is the last multiple of `dx` before `x_end`.

To get the solution at each integration step instead, select the sparse output before integrating. `dx` then has no effect.

```rust
# use ode_solvers::*;
# struct Ode;
# impl System<f64, Vector1<f64>> for Ode {
#     fn system(&self, _x: f64, y: &Vector1<f64>, dy: &mut Vector1<f64>) {
#         dy[0] = -y[0];
#     }
# }
# let (system, x0, x_end, dx) = (Ode, 0.0, 5.0, 0.1);
# let (y0, rtol, atol) = (Vector1::new(1.0), 1.0e-6, 1.0e-6);
# let mut stepper = Dopri5::new(system, x0, x_end, dx, y0, rtol, atol);
stepper.set_output(OutputType::Sparse);
```

To evaluate the solution at arbitrary points, use the [continuous output](continuous_output.md).

## Integrating backward

`Dopri5` and `Dop853` integrate backward when `x_end` is smaller than `x0`. The sign of `dx` doesn't matter.

```rust
# use ode_solvers::*;
# struct Ode;
# impl System<f64, Vector1<f64>> for Ode {
#     fn system(&self, _x: f64, y: &Vector1<f64>, dy: &mut Vector1<f64>) {
#         dy[0] = -y[0];
#     }
# }
# let (system, dx) = (Ode, 0.1);
# let (y0, rtol, atol) = (Vector1::new(1.0), 1.0e-6, 1.0e-6);
let mut stepper = Dopri5::new(system, 5.0, 0.0, dx, y0, rtol, atol);
# stepper.integrate().unwrap();
# assert!(stepper.x_out().last().unwrap().abs() < 1.0e-10);
```

With `Rk4`, the step size must be negative to integrate backward. `Rk4::new` panics otherwise.
