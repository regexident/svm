pub mod random;

use identifier::Trait as IdentifierTrait;
use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

pub struct Choices<I>
    where I: IdentifierTrait
{
    pub positive: Vec<I>,
    pub negative: Vec<I>,
}

pub trait Trait {
    fn apply<M>(&mut self, model: &M, count: usize) -> Option<Choices<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
