pub mod random;

pub mod primal {
    use label::binary::Label as BinaryLabel;
    use problem::binary::Trait as ProblemTrait;

    pub trait Trait {
        fn next<P, M>(&mut self,
                      problem: &P,
                      model: &M,
                      max_count: usize)
                      -> (BinaryLabel, Vec<P::Identifier>)
            where P: ProblemTrait;
    }
}

pub mod dual {
    use label::binary::Label as BinaryLabel;
    use problem::binary::Trait as ProblemTrait;

    pub trait Trait {
        fn next<P, M>(&mut self,
                      problem: &P,
                      model: &M,
                      max_count: usize)
                      -> ((BinaryLabel, Vec<P::Identifier>), (BinaryLabel, Vec<P::Identifier>))
            where P: ProblemTrait;
    }
}
