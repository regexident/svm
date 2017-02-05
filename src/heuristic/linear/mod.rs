pub mod random;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use label::binary::Label;
use optimizer::linear::Parameters;

pub type Sample<I> = (Label, I);

pub trait Trait {
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Vec<Sample<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
