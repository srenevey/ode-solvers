# Continuous output

A continuous output model evaluates the solution at any point of the integration interval once the integration is done. It is available with `Dopri5` only.

Create an empty model and pass it to `integrate_with_continuous_output_model`, which replaces `integrate`:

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
use ode_solvers::continuous_output_model::ContinuousOutputModel;

let mut stepper = Dopri5::new(system, x0, x_end, dx, y0, rtol, atol);
let mut model = ContinuousOutputModel::default();
stepper.integrate_with_continuous_output_model(&mut model).unwrap();

let y = model.evaluate(1.2); // Some(state)
let outside = model.evaluate(6.0); // None
# assert!((y.unwrap()[0] - (-1.2_f64).exp()).abs() < 1.0e-5);
# assert!(outside.is_none());
```

The `evaluate` method returns `None` if the point is outside the integration interval. The `bounds` method returns the limits of that interval.

## Saving a model

The model implements the `Serialize` and `Deserialize` traits of [serde](https://serde.rs/), so it can be saved and loaded independently of the system and the integration. This requires the state vector to be serializable, which is enabled by a feature of nalgebra:

```toml
[dependencies]
nalgebra = { version = "0.34", features = ["serde-serialize"] }
```
