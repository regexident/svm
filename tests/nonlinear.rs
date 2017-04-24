// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

extern crate rand;

extern crate suvema;

#[macro_use(dense_vec)]
extern crate vectors;

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod nonlinear {
    use expectest::prelude::*;

    use std::iter::FromIterator;

    use vectors::DenseVector;

    use suvema::model::binary::Trait as ModelTrait;
    use suvema::model::binary::nonlinear::Trait as NonlinearModelTrait;
    use suvema::optimizer::nonlinear::Trait;
    use suvema::problem::Trait as ProblemTrait;

    use suvema::cache::hashmap::Cache;
    use suvema::heuristic::nonlinear::simple::Heuristic;
    use suvema::kernel::rbf::Kernel;
    use suvema::label::binary::Label;
    use suvema::model::binary::nonlinear::borrowed::Model;
    use suvema::optimizer::nonlinear::smo::Optimizer;
    use suvema::parameters::nonlinear::Parameters;
    use suvema::policy::nonlinear::simple::Policy;
    use suvema::problem::binary::owned::Problem;
    use suvema::step::nonlinear::smo::Step;

    #[test]
    fn svm_js() {
        let positives = vec![dense_vec![-0.4326, 1.1909],
                             dense_vec![3.0000, 4.0000],
                             dense_vec![0.1253, -0.0376],
                             dense_vec![0.2877, 0.3273],
                             dense_vec![-1.1465, 0.1746]];
        let negatives = vec![dense_vec![1.8133, 2.1139],
                             dense_vec![2.7258, 3.0668],
                             dense_vec![1.4117, 2.0593],
                             dense_vec![4.1832, 1.9044],
                             dense_vec![1.8636, 1.1677]];

        let problem = Problem::new((Label::Positive, positives.clone()),
                                   (Label::Negative, negatives.clone()));
        let kernel = Kernel::new(0.5);
        let model = Model::default(&problem, kernel);

        let heuristic = Heuristic::default();
        let step = Step::new(Cache::default());
        let max_passes = 1000;
        let policy = Policy::new(max_passes);
        let mut optimizer = Optimizer::new(heuristic, step, policy);

        let result = optimizer.optimize(model,
                                        Parameters {
                                            c: 2.0,
                                            tolerance: 0.0001,
                                        });

        let mut valid_positives = 0;
        for positive in positives.iter() {
            let (label, _) = result.predict(positive);
            if *label == Label::Positive {
                valid_positives += 1;
            }
        }
        let mut valid_negatives = 0;
        for negative in negatives.iter() {
            let (label, _) = result.predict(negative);
            if *label == Label::Negative {
                valid_negatives += 1;
            }
        }

        let expected_positive_alphas = vec![0.8938, 1.1659, 0.5828, 0.4817, 0.9200];
        let expected_negative_alphas = vec![0.3969, 1.1706, 0.6032, 1.0096, 0.8638];

        println!("");
        for (identifier, expected) in
            result
                .identifiers(&Label::Positive)
                .zip(expected_positive_alphas) {
            let alpha = result.alpha(&identifier);
            println!("{:?}: {:?} @ {:?} (expected: {:?})",
                     identifier,
                     Label::Positive,
                     alpha,
                     expected);
            expect!(alpha).to(be_close_to(expected));
        }
        for (identifier, expected) in
            result
                .identifiers(&Label::Negative)
                .zip(expected_negative_alphas) {
            let alpha = result.alpha(&identifier);
            println!("{:?}: {:?} @ {:?} (expected: {:?})",
                     identifier,
                     Label::Negative,
                     alpha,
                     expected);
            expect!(alpha).to(be_close_to(expected));
        }

        println!("Positives: {} vs. {}", positives.len(), valid_positives);
        println!("Negatives: {} vs. {}", negatives.len(), valid_negatives);
        expect!(valid_positives).to(be_equal_to(positives.len()));
        expect!(valid_negatives).to(be_equal_to(negatives.len()));

        // panic!();
    }
}
