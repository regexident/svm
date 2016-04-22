pub mod random;

pub use problem::binary::Trait as ProblemTrait;
pub use model::binary::Trait as ModelTrait;

pub mod primal {
    pub use super::*;

    use label::binary::Label as BinaryLabel;

    pub trait Trait {
        fn next<P, M>(&mut self,
                      problem: &P,
                      model: &M,
                      max_count: usize)
                      -> (BinaryLabel, Vec<P::Identifier>)
            where P: ProblemTrait,
                  M: ModelTrait;
    }
}

pub mod dual {
	pub use super::*;
    
    use label::binary::Label as BinaryLabel;

    pub trait Trait {
        fn next<P, M>(&mut self,
                      problem: &P,
                      model: &M,
                      max_count: usize)
                      -> ((BinaryLabel, Vec<P::Identifier>), (BinaryLabel, Vec<P::Identifier>))
            where P: ProblemTrait,
                  M: ModelTrait;
    }
}
