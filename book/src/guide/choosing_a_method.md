# Choosing a method

The following explicit Runge-Kutta methods are implemented:

| Method         | Name     | Order | Error estimate order | Dense output order |
| -------------- | -------- | ----- | -------------------- | ------------------ |
| Runge-Kutta 4  | `Rk4`    | 4     | N/A                  | N/A                |
| Dormand-Prince | `Dopri5` | 5     | 4                    | 4                  |
| Dormand-Prince | `Dop853` | 8     | (5, 3)               | 7                  |

`Dopri5` is a good default. `Dop853` is usually more efficient when the tolerances are tight. `Rk4` uses a fixed step size and doesn't estimate the error. None of these methods is suited to stiff problems.

## Dopri5 and Dop853

The Dormand-Prince methods feature:

- [Adaptive step size](../background/adaptive_step_size.md) control
- Automatic initial step size selection
- Automatic stiffness detection
- Sparse or dense output

Both are created with the same arguments: the system, the initial and final values of the independent variable, the increment between two outputs, the initial state, and the relative and absolute tolerances.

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
let mut stepper = Dopri5::new(system, x0, x_end, dx, y0, rtol, atol);
```

The increment `dx` only sets where the solution is returned. The accuracy is controlled by the tolerances.

Use `from_param` instead of `new` to set the parameters of the step size controller, the maximum and initial step sizes, the maximum number of steps, or how often stiffness is tested. The arguments are listed in the [API documentation](https://docs.rs/ode_solvers).

## Rk4

`Rk4` takes its arguments in a different order: the initial state comes before the final value of the independent variable. The last argument is the step size.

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
let mut stepper = Rk4::new(system, x0, y0, x_end, dx);
```

The step size is never adjusted. If the integration interval isn't a multiple of the step size, the last step goes past `x_end`.
