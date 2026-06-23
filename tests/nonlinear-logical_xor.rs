// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod nonlinear {
    use expectest::prelude::*;

    use rand::Rng;

    use suvema::dense_vec;

    use suvema::model::binary::BinaryModel;

    use suvema::cache::hashmap::HashMapCache;
    use suvema::heuristic::nonlinear::simple::SimpleHeuristic;
    use suvema::kernel::rbf::RbfKernel;
    use suvema::label::binary::Label;
    use suvema::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel;
    use suvema::optimizer::nonlinear::Optimizer as _;
    use suvema::optimizer::nonlinear::smo::SmoOptimizer;
    use suvema::parameters::nonlinear::NonlinearParameters;
    use suvema::policy::nonlinear::simple::SimpleNonlinearPolicy;
    use suvema::problem::binary::owned::OwnedBinaryProblem;
    use suvema::step::nonlinear::smo::SmoStep;

    #[test]
    fn logical_xor() {
        let mut rng = rand::thread_rng();
        let count = 20;
        let positives: Vec<_> = (0..count)
            .map(|i| {
                if i % 2 == 0 {
                    dense_vec![
                        -1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                        1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                    ]
                } else {
                    dense_vec![
                        1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                        -1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                    ]
                }
            })
            .collect();
        let negatives: Vec<_> = (0..count)
            .map(|i| {
                if i % 2 == 0 {
                    dense_vec![
                        1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                        1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                    ]
                } else {
                    dense_vec![
                        -1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                        -1.0 + (rng.r#gen::<f64>() - 0.5) * 0.5,
                    ]
                }
            })
            .collect();

        let problem = OwnedBinaryProblem::new(
            (Label::Positive, positives.clone()),
            (Label::Negative, negatives.clone()),
        );
        let kernel = RbfKernel::new(0.5);
        let model = BorrowedNonlinearBinaryModel::default(&problem, kernel);

        let heuristic = SimpleHeuristic::default();
        let step = SmoStep::new(HashMapCache::default());
        let max_passes = 1000;
        let policy = SimpleNonlinearPolicy::new(max_passes);
        let mut optimizer = SmoOptimizer::new(heuristic, step, policy);

        let result = optimizer.optimize(model, NonlinearParameters::new(2, 1.0, 0.0001).unwrap());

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
        expect!(valid_positives).to(be_equal_to(count));
        expect!(valid_negatives).to(be_equal_to(count));
    }
}
