pub mod random;

use identifier::Trait as IdentifierTrait;
use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use label::binary::Label as BinaryLabel;

pub struct Choices<I>
    where I: IdentifierTrait
{
    pub positive: Vec<I>,
    pub negative: Vec<I>,
}

pub trait Trait {
    fn next<M>(&mut self, model: &M, count: usize) -> Option<Choices<M::Identifier>>
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
