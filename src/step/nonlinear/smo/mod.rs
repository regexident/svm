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
use heuristic::nonlinear::Sample;
use lagrange::Pair as LagrangePair;
use optimizer::nonlinear::Parameters;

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
          M::Example: ExampleTrait + ::std::fmt::Debug,
          C: CacheTrait<Identifier = I>,
          I: IdentifierTrait + ::std::fmt::Debug
{
    fn eval(&mut self,
            model: &M,
            samples: (Sample<M::Identifier>, Sample<M::Identifier>),
            parameters: &Parameters)
            -> Option<Gradient<M::Identifier>> {
        macro_rules! get {
            ($e:expr) => (match $e { Some(e) => e, None => return None })
        }
        let (first, second) = samples;
        let labels = (first.0, second.0);
        let identifiers = (first.1, second.1);
        let alphas = (first.2, second.2);
        let margins = (first.3, second.3);
        let examples = (model.example(&identifiers.0), model.example(&identifiers.1));
        let signs = (labels.0.sign(), labels.1.sign());

        let c = parameters.c;
        let bias = model.bias();
        let tolerance = parameters.tolerance;

        let BoundsOutput { low, high } = get!(Bounds::calculate(BoundsInput {
            c: c,
            tolerance: tolerance,
            labels: labels.clone(),
            alphas: alphas,
        }));

        let bounds = (low, high);

        let KernelsOutput { eta, ii, ij, jj } = get!(Kernels::calculate(KernelsInput {
            identifiers: &identifiers,
            examples: examples,
            kernel: model.kernel(),
            cache: &mut self.cache,
        }));

        let AlphasOutput { alphas: new_alphas } = get!(Alphas::calculate(AlphasInput {
            eta: eta,
            tolerance: tolerance,
            signs: signs,
            alphas: alphas,
            margins: margins,
            bounds: bounds,
        }));

        let kernels = (ii, ij, jj);

        let BiasOutput { bias: new_bias } = get!(Bias::calculate(BiasInput {
            c: c,
            bias: bias,
            signs: signs,
            margins: margins,
            alphas_old: alphas,
            alphas_new: new_alphas,
            kernels: kernels,
        }));

        let pair = if identifiers.0 <= identifiers.1 {
            LagrangePair {
                first: (identifiers.0.clone(), new_alphas.0 - alphas.0),
                second: (identifiers.1.clone(), new_alphas.1 - alphas.1),
            }
        } else {
            LagrangePair {
                first: (identifiers.1.clone(), new_alphas.1 - alphas.1),
                second: (identifiers.0.clone(), new_alphas.0 - alphas.0),
            }
        };
        Some(Gradient::new(new_bias, vec![pair]))
    }
}

#[cfg(test)]
mod test {
    use expectest::prelude::*;

    use super::*;

    use std::iter::FromIterator;

    use model::binary::Trait as ModelTrait;
    use model::binary::nonlinear::optimizable::Trait as NonlinearModelTrait;
    use step::nonlinear::Trait;

    use cache::hashmap::Cache;
    use gradient::nonlinear::Gradient;
    use kernel::rbf::Kernel;
    use lagrange::Pair as LagrangePair;
    use model::binary::nonlinear::borrowed::Model as BorrowedModel;
    use optimizer::nonlinear::Parameters;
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
        let positives = vec![
            dense_vec![ 1.0, -1.0],
            dense_vec![-1.0,  1.0],
        ];
        let negatives = vec![
            dense_vec![ 1.0,  1.0],
            dense_vec![-1.0, -1.0],
        ];

        let subjects = vec![
            Subject {
                positives: positives.clone(),
                negatives: negatives.clone(),
                choices: vec![(0, 0), (0, 1), (1, 0), (1, 1), (2, 2), (2, 3), (3, 2), (3, 3)],
                expected: None,
            },
            Subject {
                positives: positives.clone(),
                negatives: negatives.clone(),
                choices: vec![(0, 2), (2, 0), (0, 3), (3, 0), (1, 2), (2, 1), (1, 3), (3, 1)],
                expected: Some(Gradient::new(0.0, vec![
                    LagrangePair::new((0, 1.0), (1, 1.0))
                ])),
            },
        ];
        for subject in subjects {
            let problem = Problem::new(subject.positives, subject.negatives);
            for identifiers in subject.choices {
                let kernel = Kernel::new(0.5);
                let model = BorrowedModel::default(&problem, kernel);
                let cache = Cache::default();
                let mut step = Step::new(cache);
                let first_sample = (model.label(&identifiers.0),
                                    identifiers.0,
                                    0.0,
                                    model.margin(model.example(&identifiers.0)));
                let second_sample = (model.label(&identifiers.1),
                                     identifiers.1,
                                     0.0,
                                     model.margin(model.example(&identifiers.1)));
                let samples = (first_sample, second_sample);
                let parameters = Parameters {
                    c: 1.0,
                    tolerance: 0.0001,
                };
                let result = step.eval(&model, samples, &parameters);
                match (&result, &subject.expected) {
                    (&Some(ref result), &Some(ref expected)) => {
                        expect!(result.bias).to(be_close_to(expected.bias));
                        let zip = result.alphas.iter().zip(expected.alphas.iter());
                        for (result, expected) in zip {
                            if result.first.0 == expected.first.0 {
                                expect!(result.first.1).to(be_equal_to(expected.first.1));
                                expect!(result.second.1).to(be_close_to(expected.second.1));
                            } else {
                                expect!(result.first.1).to(be_equal_to(expected.second.1));
                                expect!(result.second.1).to(be_close_to(expected.first.1));
                            }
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
