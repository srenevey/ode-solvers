# Defining a system

A problem is described by two things: the type of its state vector and the equations themselves.

## State vector

The dimension of the system is set by the type of the state vector. It is convenient to declare a type alias for it:

```rust
# use ode_solvers::*;
type State = Vector3<f64>;
```

The state vectors come from the [nalgebra](https://nalgebra.org/) crate. Ode-solvers re-exports the ones you need, so you don't have to add nalgebra to your dependencies:

| Dimension              | Type                       |
| ---------------------- | -------------------------- |
| 1 to 6                 | `Vector1<T>`...`Vector6<T>` |
| Known at compile time  | `SVector<T, D>`            |
| Known at run time      | `DVector<T>`               |

For instance, a 9-dimensional system can use

```rust
# use ode_solvers::*;
type State = SVector<f64, 9>;
```

With a `DVector<T>`, the number of rows of the initial state defines the dimension of the system.

## Equations

The system of first order ODEs is defined by implementing the `System<T, V>` trait, typically for a structure containing the parameters of the model. `T` is the type of the independent variable (`f32` or `f64`) and `V` is the type of the state vector:

```rust
pub trait System<T, V> {
    fn system(&self, x: T, y: &V, dy: &mut V);
    fn solout(&mut self, _x: T, _y: &V, _dy: &V) -> bool {
        false
    }
}
```

The `system` method must write the derivatives of `y` with respect to `x` into `dy`, where `x` is the independent variable (usually time) and `y` contains the dependent variable(s). For instance, a harmonic oscillator \\(\ddot{q} = -\omega^2 q\\) becomes a system of two first order equations with \\(y = [q, \dot{q}]\\):

```rust
# use ode_solvers::*;
type State = Vector2<f64>;

struct Oscillator {
    omega: f64,
}

impl System<f64, State> for Oscillator {
    fn system(&self, _t: f64, y: &State, dy: &mut State) {
        dy[0] = y[1];
        dy[1] = -self.omega.powi(2) * y[0];
    }
}
```

The `solout` method is optional and is used to [stop the integration early](stopping_early.md).
