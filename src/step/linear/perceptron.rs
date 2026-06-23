// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Linear optimization step based on Perceptron.

use crate::example::linear::LinearExample;
use crate::model::binary::linear::optimizable::OptimizableLinearModel;
use crate::step::linear::LinearStep;
use crate::weights::Weights;

use crate::gradient::linear::LinearGradient;
use crate::heuristic::linear::LinearSampleSet;
use crate::parameters::linear::LinearParameters;

/// Linear optimization step based on Perceptron.
#[derive(Default)]
pub struct PerceptronStep {}

impl<M> LinearStep<M> for PerceptronStep
where
    M: OptimizableLinearModel,
    M::Example: LinearExample<Scalar = f64>,
{
    fn eval(
        &mut self,
        model: &M,
        sample_set: LinearSampleSet<M::Identifier>,
        parameters: &LinearParameters,
    ) -> Option<LinearGradient<M::Example>> {
        let results = sample_set
            .samples
            .into_iter()
            .filter_map(|(identifier, sample)| {
                let expected = sample.sign;
                if (expected * sample.margin) <= parameters.c {
                    let error = expected - sample.margin;
                    Some((
                        error,
                        model
                            .example(&identifier)
                            .expect("identifier is from the heuristic's sample set"),
                    ))
                } else {
                    None
                }
            });
        let mut gradient: LinearGradient<M::Example> = LinearGradient::default();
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

    use crate::step::linear::LinearStep;

    use crate::gradient::linear::LinearGradient;
    use crate::heuristic::linear::LinearSample;
    use crate::label::binary::Label;
    use crate::model::binary::linear::borrowed::BorrowedLinearBinaryModel as BorrowedModel;
    use crate::parameters::linear::LinearParameters;
    use crate::problem::binary::owned::OwnedBinaryProblem;

    #[test]
    fn optimize() {
        let positives = vec![dense_vec![0.0, 0.1, 0.2]];
        let negatives = vec![dense_vec![-0.0, -0.1, -0.2]];
        let problem =
            OwnedBinaryProblem::new((Label::Positive, positives), (Label::Negative, negatives));
        let model = BorrowedModel::default(&problem);
        let mut step = PerceptronStep::default();
        let parameters = LinearParameters::new(2, 1.0, 0.0001).unwrap();
        let sample_set = LinearSampleSet {
            samples: vec![
                (
                    0,
                    LinearSample {
                        sign: 1.0,
                        margin: 0.0,
                    },
                ),
                (
                    1,
                    LinearSample {
                        sign: -1.0,
                        margin: 0.0,
                    },
                ),
            ],
        };
        let gradient = step.eval(&model, sample_set, &parameters).unwrap();
        println!("actual bias: {:?}", gradient.bias);
        println!("actual weights: {:?}", gradient.weights);
        expect!(gradient).to(be_equal_to(LinearGradient {
            bias: 0.0,
            weights: dense_vec![0.0, 0.2, 0.4],
        }));
    }
}
