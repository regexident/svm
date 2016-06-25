pub mod random;

pub mod primal {
    use super::*;

    use label::binary::Label as BinaryLabel;
    use problem::binary::Trait as ProblemTrait;
    use model::binary::Trait as ModelTrait;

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
    use super::*;

    use label::binary::Label as BinaryLabel;
    use problem::binary::Trait as ProblemTrait;
    use model::binary::Trait as ModelTrait;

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
