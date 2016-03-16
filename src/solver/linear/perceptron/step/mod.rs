pub mod gradient_descent;
// pub mod batch;
// pub mod stochastic;

use problem::binary::Trait as BinaryProblemTrait;
use model::binary::linear::Trait as BinaryLinearModelTrait;
use example::vector::linear::Trait as LinearExampleTrait;

pub struct Delta<W> {
    pub bias: f64,
    pub weights: W,
}

pub struct Input<'a, P, M>
    where P: 'a + BinaryProblemTrait<Example=M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait,
{
    pub eta: f64,
    pub momentum: f64,
    pub epoch: usize,
    pub problem: &'a P,
    pub model: M,
    pub delta: Delta<M::Weights>,
}

pub struct Output<'a, P, M>
    where P: 'a + BinaryProblemTrait<Example=M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait, {
    pub error: f64,
    pub epoch: usize,
    pub problem: &'a P,
    pub model: M,
    pub delta: Delta<M::Weights>,
}

pub trait Trait {
    fn eval<'a, P, M>(&mut self, input: Input<'a, P, M>) -> Output<'a, P, M>
    where P: BinaryProblemTrait<Example=M::Example>,
          M: BinaryLinearModelTrait,
          P::Example: LinearExampleTrait;
}

// struct Basic {
// constant: f64,
// fn eval(&self, iteration: usize) -> f64 {
// self.constant / (iteration.into() + self.constant)
// }
// }
//
// struct Pegasos {
// lambda: f64,
// fn eval(&self, iteration: usize) -> f64 {
// 1.0 / (self.lambda * iteration.into())
// }
// }
//
// struct Constant {
// constant: f64,
// fn eval(&self, iteration: usize) -> f64 {
// self.constant
// }
// }
//
//
