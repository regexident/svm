//! Policies used to influence optimization updates.

pub mod linear;
pub mod nonlinear;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}
