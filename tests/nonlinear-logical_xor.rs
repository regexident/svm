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

    use rand::{self, Rng};

    use vectors::DenseVector;

    use suvema::model::binary::Trait as ModelTrait;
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
    fn logical_xor() {
        let mut rng: rand::XorShiftRng = rand::weak_rng();
        let count = 20;
        let positives: Vec<_> = (0..count)
            .map(|i| if i % 2 == 0 {
                     dense_vec![
                    -1.0 + (rng.next_f64() - 0.5) * 0.5,
                     1.0 + (rng.next_f64() - 0.5) * 0.5,
                ]
                 } else {
                     dense_vec![
                     1.0 + (rng.next_f64() - 0.5) * 0.5,
                    -1.0 + (rng.next_f64() - 0.5) * 0.5,
                ]
                 })
            .collect();
        let negatives: Vec<_> = (0..count)
            .map(|i| if i % 2 == 0 {
                     dense_vec![
                    1.0 + (rng.next_f64() - 0.5) * 0.5,
                    1.0 + (rng.next_f64() - 0.5) * 0.5,
                ]
                 } else {
                     dense_vec![
                    -1.0 + (rng.next_f64() - 0.5) * 0.5,
                    -1.0 + (rng.next_f64() - 0.5) * 0.5,
                ]
                 })
            .collect();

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
                                            c: 1.0,
                                            tolerance: 0.0001,
                                        });

        let mut valid_positives = 0;
        for positive in positives {
            let (label, _) = result.predict(&positive);
            if *label == Label::Positive {
                valid_positives += 1;
            }
        }
        let mut valid_negatives = 0;
        for negative in negatives {
            let (label, _) = result.predict(&negative);
            if *label == Label::Negative {
                valid_negatives += 1;
            }
        }
        // println!("{:?}", result);
        println!("Positives: {} vs. {}", count, valid_positives);
        println!("Negatives: {} vs. {}", count, valid_negatives);
        // expect!(valid_positives).to(be_equal_to(count));
        // expect!(valid_negatives).to(be_equal_to(count));
    }
}
