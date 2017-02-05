pub mod simple;

use example::nonlinear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;

use label::binary::Label as BinaryLabel;
use optimizer::nonlinear::Parameters;

#[derive(Debug)]
pub struct Choices<I>
    where I: IdentifierTrait
{
    pub labels: (BinaryLabel, BinaryLabel),
    pub identifiers: (I, I),
    pub alphas: (f64, f64),
    pub margins: (f64, f64),
}

pub trait Trait {
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Option<Choices<M::Identifier>>
        where M: NonlinearModelTrait,
              M::Example: ExampleTrait;

    /// Returns `true` iff the Karush–Kuhn–Tucker (KKT) conditions is violated, `false` otherwise.
    fn violates_kkt(sign: f64, margin: f64, alpha: f64, tolerance: f64, c: f64) -> bool {
        let e = margin - sign;
        ((e < -tolerance) && (alpha < c)) || ((e > tolerance) && (alpha > 0.0))
    }
}
