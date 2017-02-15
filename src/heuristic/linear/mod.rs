//! Heuristics used to speed up/stear linear optimization.

pub mod random;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use label::binary::Label;
use optimizer::linear::Parameters;

/// Sample instance returned by heuristic: `(label, identifier)`.
pub type Sample<I> = (Label, I);

/// A trait for Heuristics.
pub trait Trait {
    /// Returns an optimal sample set for a given model.
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Vec<Sample<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
