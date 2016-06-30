use label::binary::Label as BinaryLabel;
use problem::binary::Trait as ProblemTrait;

pub trait Trait {
    fn next<P, M>(&mut self,
                  problem: &P,
                  model: &M)
                  -> ((BinaryLabel, P::Identifier), (BinaryLabel, P::Identifier))
        where P: ProblemTrait;
}
