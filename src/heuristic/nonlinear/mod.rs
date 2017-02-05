pub mod simple;

use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use label::binary::Label as BinaryLabel;
use optimizer::nonlinear::Parameters;

/// Tuple of (label, identifier, alpha, margin)
pub type Sample<I> = (BinaryLabel, I, f64, f64);

pub trait Trait {
    fn apply<M>(&mut self,
                model: &M,
                parameters: &Parameters)
                -> Option<(Sample<M::Identifier>, Sample<M::Identifier>)>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait;

    /// Returns `true` iff the Karush–Kuhn–Tucker (KKT) conditions is violated, `false` otherwise.
    fn violates_kkt(sign: f64, margin: f64, alpha: f64, tolerance: f64, c: f64) -> bool {
        let e = margin - sign;
        ((e < -tolerance) && (alpha < c)) || ((e > tolerance) && (alpha > 0.0))
    }
}
