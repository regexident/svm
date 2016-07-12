use example::linear::Trait as ExampleTrait;
use model::binary::linear::optimizable::Trait as OptimizableLinearModelTrait;
use step::linear::Trait;
use weights::Trait as WeightsTrait;

use gradient::linear::Gradient;
use heuristic::linear::Choices;
use optimizer::linear::Parameters;

pub struct Step {

}

impl Step {
    #[inline]
    pub fn new() -> Self {
        Step {}
    }
}

impl<M> Trait<M> for Step
    where M: OptimizableLinearModelTrait,
          M::Example: ExampleTrait
{
    fn eval(&mut self,
            model: &M,
            choices: Choices<M::Identifier>,
            parameters: &Parameters)
            -> Option<Gradient<M::Example>> {
        let Choices { positive, negative } = choices;
        let pos = positive.into_iter()
            .map(|identifier| {
                let example = model.example(&identifier).expect("Dangling identifier.");
                (1.0, example)
            });
        let neg = negative.into_iter()
            .map(|identifier| {
                let example = model.example(&identifier).expect("Dangling identifier.");
                (-1.0, example)
            });
        // FIXME: calculate these in parallel:
        let results = pos.chain(neg).filter_map(|(expected, example)| {
            let margin = model.margin(example);
            if (expected * margin) <= parameters.c {
                let error = expected - margin;
                Some((error, example))
            } else {
                None
            }
        });
        let mut gradient: Gradient<M::Example> = Gradient::default();
        for (error, example) in results {
            if (error > (0.0 - parameters.tolerance)) && (error < (0.0 + parameters.tolerance)) {
                continue;
            }
            gradient.bias += error;
            gradient.weights.apply_example(example, error);
        }
        Some(gradient)
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use step::linear::Trait;

    use gradient::linear::Gradient;
    use heuristic::linear::Choices;
    use model::binary::linear::borrowed::Model as BorrowedModel;
    use optimizer::linear::Parameters;
    use problem::binary::owned::Problem;
    use vector::dense::Vector;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem = Problem::new(positives, negatives);
        let model = BorrowedModel::default(&problem);
        let mut step = Step::new();
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let choices = Choices {
            positive: vec![0],
            negative: vec![1],
        };
        let gradient = step.eval(&model, choices, &parameters).unwrap();
        expect!(gradient).to(be_equal_to(Gradient {
            bias: 0.0,
            weights: dense_vec![0.0, 0.2, 0.4],
        }));
    }
}
