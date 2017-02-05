extern crate rand;

#[macro_use(dense_vec)]
extern crate suvema;

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod nonlinear {
    use rand::{self, Rng};
    use expectest::prelude::*;

    use std::iter::FromIterator;

    use suvema::model::binary::Trait as ModelTrait;
    use suvema::optimizer::nonlinear::Trait;

    use suvema::cache::hashmap::Cache;
    use suvema::heuristic::nonlinear::simple::Heuristic;
    use suvema::kernel::rbf::Kernel;
    use suvema::label::binary::Label;
    use suvema::model::binary::nonlinear::borrowed::Model;
    use suvema::optimizer::nonlinear::smo::Optimizer;
    use suvema::optimizer::nonlinear::Parameters;
    use suvema::policy::nonlinear::simple::Policy;
    use suvema::problem::binary::owned::Problem;
    use suvema::step::nonlinear::smo::Step;
    use suvema::vector::dense::Vector;

    #[test]
    fn logical_xor() {
        let mut rng: rand::XorShiftRng = rand::weak_rng();
        let count = 100;
        let positives: Vec<_> = (0..count).map(|i| {
            if i % 2 == 0 {
                dense_vec![
                    -1.0 + (rng.next_f64() - 0.5),
                     1.0 + (rng.next_f64() - 0.5),
                ]
            } else {
                dense_vec![
                     1.0 + (rng.next_f64() - 0.5),
                    -1.0 + (rng.next_f64() - 0.5),
                ]
            }
        }).collect();
        let negatives: Vec<_> = (0..count).map(|i| {
            if i % 2 == 0 {
                dense_vec![
                    1.0 + (rng.next_f64() - 0.5),
                    1.0 + (rng.next_f64() - 0.5),
                ]
            } else {
                dense_vec![
                    -1.0 + (rng.next_f64() - 0.5),
                    -1.0 + (rng.next_f64() - 0.5),
                ]
            }
        }).collect();
        let max_passes = 100;
        let problem = Problem::new(positives.clone(), negatives.clone());
        let kernel = Kernel::new(0.5);
        let model = Model::default(&problem, kernel);
        let heuristic = Heuristic::default();
        let cache = Cache::new();
        let step = Step::new(cache);
        let parameters = Parameters {
            c: 1.0,
            tolerance: 0.0001,
        };
        let policy = Policy::new(max_passes);
        let mut optimizer = Optimizer::new(heuristic, step, parameters);
        let result = optimizer.optimize(model, policy);
        for positive in positives {
            let (label, _) = result.predict(&positive);
            expect!(label).to(be_equal_to(Label::Positive));
        }
        for negative in negatives {
            let (label, _) = result.predict(&negative);
            expect!(label).to(be_equal_to(Label::Negative));
        }
    }
}
