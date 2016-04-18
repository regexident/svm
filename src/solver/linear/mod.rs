pub mod perceptron;

use example::linear::Trait as LinearExampleTrait;
use problem::binary::Trait as BinaryProblemTrait;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}

#[derive(PartialEq, Debug)]
pub enum Error {
    NotEnoughExamples,
}

#[derive(PartialEq, Debug)]
pub struct Input<'a, P> where P: 'a {
    pub max_epochs: usize,
    pub problem: &'a P,
}

pub struct Output<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait {
    pub bias: f64,
    pub weights: <P::Example as LinearExampleTrait>::Weights,
}

impl<P> PartialEq<Output<P>> for Output<P>
    where P: BinaryProblemTrait,
          P::Example: LinearExampleTrait,
          <P::Example as LinearExampleTrait>::Weights: PartialEq {
    fn eq(&self, other: &Output<P>) -> bool {
        self.bias.eq(&other.bias) && self.weights.eq(&other.weights)
    }
}

impl<P> ::std::fmt::Debug for Output<P>
where P: BinaryProblemTrait,
      P::Example: LinearExampleTrait,
      <P::Example as LinearExampleTrait>::Weights: ::std::fmt::Debug
{
    fn fmt(&self, f: &mut ::std::fmt::Formatter) -> ::std::fmt::Result {
        let _ = write!(f, "{{ ");
        let _ = write!(f, "bias: {}, ", self.bias);
        let _ = write!(f, "weights: {:?}", self.weights);
        let _ = write!(f, " }}");
        Ok(())
    }
}

pub trait Trait<P>
where P: BinaryProblemTrait,
      P::Example: LinearExampleTrait {
    fn solve<F>(&mut self, input: Input<P>, policy: F) -> Result<Output<P>, Error>
        where F: FnMut(&Output<P>, Output<P>, f64) -> Action<Output<P>>;
}
