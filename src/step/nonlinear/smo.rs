// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear optimization step based on Sequential Minimal Optimization.

mod alphas;
mod bias;
mod bounds;
mod kernels;

use crate::cache::Cache;
use crate::example::nonlinear::NonlinearExample;
use crate::model::binary::nonlinear::optimizable::OptimizableModel;
use std::hash::Hash;

use crate::gradient::nonlinear::NonlinearGradient;
use crate::heuristic::nonlinear::NonlinearSampleSet;
use crate::lagrange::Multiplier as LagrangeMultiplier;
use crate::parameters::nonlinear::NonlinearParameters;

use crate::step::nonlinear::smo::alphas::{Alphas, SmoAlphasInput, SmoAlphasOutput};
use crate::step::nonlinear::smo::bias::{Bias, SmoBiasInput, SmoBiasOutput};
use crate::step::nonlinear::smo::bounds::{Bounds, SmoBoundsInput, SmoBoundsOutput};
use crate::step::nonlinear::smo::kernels::{Kernels, SmoKernelsInput, SmoKernelsOutput};

/// Non-linear optimization step based on Sequential Minimal Optimization.
#[derive(Default)]
pub struct SmoStep<C>
where
    C: Cache,
{
    cache: C,
}

impl<C> SmoStep<C>
where
    C: Cache,
{
    pub fn new<I>(cache: C) -> Self
    where
        C: Cache<Identifier = I>,
        I: Eq + Ord + Hash + Copy,
    {
        SmoStep { cache }
    }
}

impl<M, C> super::Step<M> for SmoStep<C>
where
    M: OptimizableModel,
    C: Cache<Identifier = M::Identifier>,
    M::Example: NonlinearExample,
    C: Cache,
{
    fn eval(
        &mut self,
        model: &M,
        sample_set: NonlinearSampleSet<M::Identifier>,
        parameters: &NonlinearParameters,
    ) -> Option<NonlinearGradient<M::Identifier>> {
        macro_rules! get {
            ($e:expr) => {
                match $e {
                    Some(e) => e,
                    None => return None,
                }
            };
        }
        let NonlinearSampleSet {
            identifiers,
            signs,
            alphas,
            margins,
        } = sample_set;
        let examples = (
            model
                .example(&identifiers.0)
                .expect("identifier is from the heuristic's sample set"),
            model
                .example(&identifiers.1)
                .expect("identifier is from the heuristic's sample set"),
        );

        let c = parameters.c;
        let bias = model.bias();
        let tolerance = parameters.tolerance;
        let equal_signs = signs.0.is_sign_positive() == signs.1.is_sign_positive();

        let bounds_input = SmoBoundsInput {
            c,
            tolerance,
            equal_signs,
            alphas,
        };
        let SmoBoundsOutput { low, high } = get!(Bounds::calculate(bounds_input));

        let bounds = (low, high);

        let kernels_input = SmoKernelsInput {
            identifiers: &identifiers,
            examples,
            kernel: model.kernel(),
            cache: &mut self.cache,
        };
        let SmoKernelsOutput { eta, ii, ij, jj } = get!(Kernels::calculate(kernels_input));

        let alphas_input = SmoAlphasInput {
            eta,
            tolerance,
            signs,
            alphas,
            margins,
            bounds,
        };
        let SmoAlphasOutput { alphas: new_alphas } = get!(Alphas::calculate(alphas_input));

        let kernels = (ii, ij, jj);

        let bias_input = SmoBiasInput {
            c,
            bias,
            signs,
            margins,
            alphas_old: alphas,
            alphas_new: new_alphas,
            kernels,
        };
        let SmoBiasOutput { bias: new_bias } = get!(Bias::calculate(bias_input));

        let bias_delta = new_bias - bias;
        let alpha_deltas = vec![
            LagrangeMultiplier::new_unchecked(identifiers.0, new_alphas.0 - alphas.0),
            LagrangeMultiplier::new_unchecked(identifiers.1, new_alphas.1 - alphas.1),
        ];
        Some(NonlinearGradient::new(bias_delta, alpha_deltas))
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use super::super::Step as _;
    use crate::model::binary::BinaryModel;

    use crate::cache::hashmap::HashMapCache;
    use crate::gradient::nonlinear::NonlinearGradient;
    use crate::heuristic::nonlinear::{NonlinearSample, NonlinearSampleSet};
    use crate::kernel::rbf::RbfKernel;
    use crate::label::binary::Label;
    use crate::lagrange::Multiplier;
    use crate::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel;
    use crate::parameters::nonlinear::NonlinearParameters;
    use crate::problem::Problem as _;
    use crate::problem::binary::owned::OwnedBinaryProblem;
    use vectors::dense::DenseVec;

    #[test]
    fn eval() {
        struct Subject {
            positives: Vec<DenseVec<f64>>,
            negatives: Vec<DenseVec<f64>>,
            choices: Vec<(usize, usize)>,
            expected: Option<NonlinearGradient<usize>>,
        }
        let positives = vec![dense_vec![1.0, -1.0], dense_vec![-1.0, 1.0]];
        let negatives = vec![dense_vec![1.0, 1.0], dense_vec![-1.0, -1.0]];

        let subjects = vec![
            Subject {
                positives: positives.clone(),
                negatives: negatives.clone(),
                choices: vec![
                    (0, 0),
                    (0, 1),
                    (1, 0),
                    (1, 1),
                    (2, 2),
                    (2, 3),
                    (3, 2),
                    (3, 3),
                ],
                expected: None,
            },
            Subject {
                positives: positives.clone(),
                negatives: negatives.clone(),
                choices: vec![
                    (0, 2),
                    (2, 0),
                    (0, 3),
                    (3, 0),
                    (1, 2),
                    (2, 1),
                    (1, 3),
                    (3, 1),
                ],
                expected: Some(NonlinearGradient::new(
                    0.0,
                    vec![
                        Multiplier::new(0, 1.0).unwrap(),
                        Multiplier::new(1, 1.0).unwrap(),
                    ],
                )),
            },
        ];
        for subject in subjects {
            let problem = OwnedBinaryProblem::new(
                (Label::Positive, subject.positives),
                (Label::Negative, subject.negatives),
            );
            for identifiers in subject.choices {
                let kernel = RbfKernel::new(0.5);
                let model = BorrowedNonlinearBinaryModel::default(&problem, kernel);
                let cache = HashMapCache::default();
                let mut step = SmoStep::new(cache);
                let lhs_identifier = identifiers.0;
                let lhs_sample = NonlinearSample {
                    sign: model.sign(
                        model
                            .label(&identifiers.0)
                            .expect("identifier is from a valid problem"),
                    ),
                    alpha: 0.0,
                    margin: model.margin(
                        model
                            .example(&identifiers.0)
                            .expect("identifier is from a valid problem"),
                    ),
                };
                let rhs_identifier = identifiers.1;
                let rhs_sample = NonlinearSample {
                    sign: model.sign(
                        model
                            .label(&identifiers.1)
                            .expect("identifier is from a valid problem"),
                    ),
                    alpha: 0.0,
                    margin: model.margin(
                        model
                            .example(&identifiers.1)
                            .expect("identifier is from a valid problem"),
                    ),
                };
                let identifiers = (lhs_identifier, rhs_identifier);
                let samples = (lhs_sample, rhs_sample);
                let sample_set = NonlinearSampleSet::new(identifiers, samples);
                let parameters = NonlinearParameters::new(2, 1.0, 0.0001).unwrap();
                let result = step.eval(&model, sample_set, &parameters);
                match (&result, &subject.expected) {
                    (Some(result), Some(expected)) => {
                        expect!(result.bias()).to(be_close_to(expected.bias()));
                        let zip = result.alphas().iter().zip(expected.alphas().iter());
                        for (result, expected) in zip {
                            expect!(result.alpha()).to(be_equal_to(expected.alpha()));
                        }
                    }
                    (Some(result), None) => panic!("Expected None, found {:?}.", result),
                    (None, Some(expected)) => panic!("Expected {:?}, found None.", expected),
                    (None, None) => {}
                }
            }
        }
    }
}
