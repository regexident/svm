pub mod random;

use example::linear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use optimizer::linear::Parameters;

#[derive(Debug)]
pub struct Choices<I>
    where I: IdentifierTrait
{
    pub positive: Vec<I>,
    pub negative: Vec<I>,
}

pub trait Trait {
    fn apply<M>(&mut self, model: &M, parameters: &Parameters) -> Choices<M::Identifier>
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
