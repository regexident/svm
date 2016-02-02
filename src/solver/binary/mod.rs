use std::result;

use kernel::Kernel as KernelTrait;
use label::Label as LabelTrait;
use example::Example as ExampleTrait;

use label::binary::Label as BinaryLabel;

pub struct SolverInput<K, L, E>
where K: KernelTrait, L: LabelTrait, E: ExampleTrait {
    pub kernel: K,
    pub labels: (L, L),
    pub examples: Vec<(BinaryLabel, E)>,
}

pub struct SolverOutput<K, L, E>
where K: KernelTrait, L: LabelTrait, E: ExampleTrait {
    pub bias: f64,
    pub alphas: Vec<f64>,
    pub kernel: K,
    pub labels: (L, L),
    pub examples: Vec<(BinaryLabel, E)>,
}

#[derive(Debug)]
pub enum Error {
    NotEnoughExamples
}

pub type Result<M> = result::Result<M, Error>;

pub trait Solver {
    fn solve<K, L, E, I>(&mut self, labels: (L, L), examples: I) -> Result<SolverOutput<K, L, E>>
        where K: KernelTrait, L: LabelTrait, E: ExampleTrait, I: Iterator<Item=(BinaryLabel, E)>;
}
