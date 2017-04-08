// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

//! Non-linear optimization step based on Sequential Minimal Optimization.

mod alphas;
mod bias;
mod bounds;
mod kernels;

use cache::Trait as CacheTrait;
use example::nonlinear::Trait as ExampleTrait;
use identifier::Trait as IdentifierTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use step::nonlinear::Trait;

use gradient::nonlinear::Gradient;
use heuristic::nonlinear::SampleSet;
use lagrange::Multiplier as LagrangeMultiplier;
use parameters::nonlinear::Parameters;

use step::nonlinear::smo::alphas::{Alphas, Input as AlphasInput, Output as AlphasOutput};
use step::nonlinear::smo::bias::{Bias, Input as BiasInput, Output as BiasOutput};
use step::nonlinear::smo::bounds::{Bounds, Input as BoundsInput, Output as BoundsOutput};
use step::nonlinear::smo::kernels::{Kernels, Input as KernelsInput, Output as KernelsOutput};

/// Non-linear optimization step based on Sequential Minimal Optimization.
#[derive(Default)]
pub struct Step<C, I>
    where C: CacheTrait<Identifier = I>,
          I: IdentifierTrait
{
    cache: C,
}

impl<C, I> Step<C, I>
    where C: CacheTrait<Identifier = I>,
          I: IdentifierTrait
{
    pub fn new(cache: C) -> Self {
        Step { cache: cache }
    }
}

impl<M, C, I> Trait<M> for Step<C, I>
    where M: ModelTrait<Identifier = I>,
          M::Example: ExampleTrait,
          C: CacheTrait<Identifier = I>,
          I: IdentifierTrait
{
    #[cfg_attr(feature="flame_it", flame)]
    fn eval(
        &mut self,
        model: &M,
        sample_set: SampleSet<M::Identifier>,
        parameters: &Parameters
    ) -> Option<Gradient<M::Identifier>> {
        macro_rules! get {
            ($e:expr) => (match $e { Some(e) => e, None => return None })
        }
        let SampleSet { lhs, rhs } = sample_set;
        let identifiers = (lhs.identifier, rhs.identifier);
        let signs = (lhs.sign, rhs.sign);
        let alphas = (lhs.alpha, rhs.alpha);
        let margins = (lhs.margin, rhs.margin);
        let examples = (model.example(&identifiers.0), model.example(&identifiers.1));

        let c = parameters.c;
        let bias = model.bias();
        let tolerance = parameters.tolerance;
        let equal_signs = signs.0.is_sign_positive() == signs.1.is_sign_positive();

        let bounds_input = BoundsInput {
            c: c,
            tolerance: tolerance,
            equal_signs: equal_signs,
            alphas: alphas,
        };
        let BoundsOutput { low, high } = get!(Bounds::calculate(bounds_input));

        let bounds = (low, high);

        let kernels_input = KernelsInput {
            identifiers: &identifiers,
            examples: examples,
            kernel: model.kernel(),
            cache: &mut self.cache,
        };
        let KernelsOutput { eta, ii, ij, jj } = get!(Kernels::calculate(kernels_input));

        let alphas_input = AlphasInput {
            eta: eta,
            tolerance: tolerance,
            signs: signs,
            alphas: alphas,
            margins: margins,
            bounds: bounds,
        };
        let AlphasOutput { alphas: new_alphas } = get!(Alphas::calculate(alphas_input));

        let kernels = (ii, ij, jj);

        let bias_input = BiasInput {
            c: c,
            bias: bias,
            signs: signs,
            margins: margins,
            alphas_old: alphas,
            alphas_new: new_alphas,
            kernels: kernels,
        };
        let BiasOutput { bias: new_bias } = get!(Bias::calculate(bias_input));

        let bias_delta = new_bias - bias;
        let alpha_deltas = vec![LagrangeMultiplier {
                                    identifier: identifiers.0,
                                    alpha: new_alphas.0 - alphas.0,
                                },
                                LagrangeMultiplier {
                                    identifier: identifiers.1,
                                    alpha: new_alphas.1 - alphas.1,
                                }];
        Some(Gradient::new(bias_delta, alpha_deltas))
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use model::binary::Trait as ModelTrait;
    use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;
    use problem::Trait as ProblemTrait;
    use step::nonlinear::Trait;

    use cache::hashmap::Cache;
    use heuristic::nonlinear::{Sample, SampleSet};
    use gradient::nonlinear::Gradient;
    use kernel::rbf::Kernel;
    use label::binary::Label;
    use lagrange::Multiplier;
    use model::binary::nonlinear::borrowed::Model;
    use parameters::nonlinear::Parameters;
    use problem::binary::owned::Problem;
    use vectors::DenseVector;

    #[test]
    fn eval() {
        struct Subject {
            positives: Vec<DenseVector<f64>>,
            negatives: Vec<DenseVector<f64>>,
            choices: Vec<(usize, usize)>,
            expected: Option<Gradient<usize>>,
        }
        let positives = vec![dense_vec![1.0, -1.0], dense_vec![-1.0, 1.0]];
        let negatives = vec![dense_vec![1.0, 1.0], dense_vec![-1.0, -1.0]];

        let subjects =
            vec![Subject {
                     positives: positives.clone(),
                     negatives: negatives.clone(),
                     choices: vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)],
                     expected: None,
                 },
                 Subject {
                     positives: positives.clone(),
                     negatives: negatives.clone(),
                     choices: vec![(0, 2), (2, 0), (0, 3), (3, 0), (1, 2), (2, 1), (1, 3), (3, 1)],
                     expected: Some(Gradient::new(0.0,
                                                  vec![Multiplier {
                                                           identifier: 0,
                                                           alpha: 1.0,
                                                       },
                                                       Multiplier {
                                                           identifier: 1,
                                                           alpha: 1.0,
                                                       }])),
                 }];
        for subject in subjects {
            let problem = Problem::new((Label::Positive, subject.positives),
                                       (Label::Negative, subject.negatives));
            for identifiers in subject.choices {
                let kernel = Kernel::new(0.5);
                let model = Model::default(&problem, kernel);
                let cache = Cache::default();
                let mut step = Step::new(cache);
                let lhs_sample = Sample {
                    identifier: identifiers.0,
                    sign: model.sign(model.label(&identifiers.0)),
                    alpha: 0.0,
                    margin: model.margin(model.example(&identifiers.0)),
                };
                let rhs_sample = Sample {
                    identifier: identifiers.1,
                    sign: model.sign(model.label(&identifiers.1)),
                    alpha: 0.0,
                    margin: model.margin(model.example(&identifiers.1)),
                };
                let sample_set = SampleSet {
                    lhs: lhs_sample,
                    rhs: rhs_sample,
                };
                let parameters = Parameters {
                    c: 1.0,
                    tolerance: 0.0001,
                };
                let result = step.eval(&model, sample_set, &parameters);
                match (&result, &subject.expected) {
                    (&Some(ref result), &Some(ref expected)) => {
                        expect!(result.bias).to(be_close_to(expected.bias));
                        let zip = result.alphas.iter().zip(expected.alphas.iter());
                        for (result, expected) in zip {
                            expect!(result.alpha).to(be_equal_to(expected.alpha));
                        }
                    }
                    (&Some(ref result), &None) => panic!("Expected None, found {:?}.", result),
                    (&None, &Some(ref expected)) => panic!("Expected {:?}, found None.", expected),
                    (&None, &None) => {}
                }
            }
        }
    }
}
