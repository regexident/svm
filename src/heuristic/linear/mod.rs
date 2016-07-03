pub mod random;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;

use label::binary::Label as BinaryLabel;

pub trait Trait {
    fn next<M>(&mut self,
               model: &M,
               max_count: usize)
               -> ((BinaryLabel, Vec<M::Identifier>), (BinaryLabel, Vec<M::Identifier>))
        where M: ModelTrait,
              M::Example: ExampleTrait;
}
