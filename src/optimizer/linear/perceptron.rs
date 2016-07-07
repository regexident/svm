use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as ModelTrait;
use step::linear::Trait as StepTrait;
use optimizer::linear::Trait;
use policy::linear::Trait as PolicyTrait;

use policy::Action;
use error::linear::Error;

pub struct Optimizer<S> {
    step: S,
}

impl<S> Optimizer<S> {
    pub fn new(step: S) -> Optimizer<S> {
        Optimizer { step: step }
    }
}

impl<S, M> Trait<M> for Optimizer<S>
    where S: StepTrait<M>,
          M: ModelTrait,
          M::Example: ExampleTrait
{
    fn optimize<F>(&mut self, mut model: M, mut policy: F) -> Result<M, Error>
        where F: PolicyTrait<M>
    {
        for _ in 1.. {
            let (error, gradient) = try!(self.step.eval(&model));
            match policy.eval(&model, gradient, error) {
                Action::Continue(gradient) => {
                    model.update(gradient);
                }
                Action::Stop => break,
            }
        }
        Ok(model)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use example::linear::Trait as ExampleTrait;
    use model::binary::linear::optimizable::Trait as ModelTrait;
    use step::linear::Trait as StepTrait;
    use optimizer::linear::Trait;

    use vector::dense::Vector;
    use problem::binary::owned::Problem;
    use model::binary::linear::borrowed::Model;
    use gradient::linear::Gradient;
    use policy::linear::constant::Policy;
    use error::linear::Error;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

    struct DummyStep;

    impl<M> StepTrait<M> for DummyStep
        where M: ModelTrait,
              M::Example: ExampleTrait
    {
        fn eval(&mut self, _model: &M) -> Result<(f64, Gradient<M::Example>), Error> {
            Ok((0.0, Gradient::default()))
        }
    }

    #[test]
    fn optimize() {
        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let max_eta = 0.1;
        let max_epochs = 10;
        let problem = Problem::new(positives, negatives);
        let model = Model::default(&problem);
        let step = DummyStep {};
        let policy = Policy::new(max_eta, max_epochs);
        let mut optimizer = Optimizer::new(step);
        let result = optimizer.optimize(model, policy);
        expect!(result).to(be_ok());
    }
}
