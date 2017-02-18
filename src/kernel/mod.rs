//! Kernels used by nonlinear models.

pub mod rbf;
/// Linear kernel.
pub mod linear;
/// Polynomial kernel.
pub mod polynomial;
/// Sigmoid kernel.
pub mod sigmoid;

use example::Trait as ExampleTrait;

/// A trait for kernels.
/// FIXME: Add description of rules for kernels.
pub trait Trait<E>: Clone
    where E: ExampleTrait
{
    fn eval(&self, lhs: &E, rhs: &E) -> f64;
}
