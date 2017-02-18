// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

extern crate suvema;

#[macro_use(dense_vec)]
extern crate vectors;

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod linear {
    use expectest::prelude::*;

    use std::iter::FromIterator;

    use vectors::DenseVector;

    use suvema::model::binary::Trait as ModelTrait;
    use suvema::optimizer::linear::Trait;

    use suvema::heuristic::linear::random::Heuristic;
    use suvema::label::binary::Label;
    use suvema::model::binary::linear::borrowed::Model;
    use suvema::optimizer::linear::perceptron::Optimizer;
    use suvema::optimizer::linear::Parameters;
    use suvema::policy::linear::simple::Policy;
    use suvema::problem::binary::owned::Problem;
    use suvema::step::linear::perceptron::Step;

    #[test]
    fn logical_and() {
        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let problem = Problem::new(positives.clone(), negatives.clone());
        let model = Model::default(&problem);
        let max_eta = 0.1;
        let max_epochs = 1000;
        let policy = Policy::new(max_eta, max_epochs);
        let heuristic = Heuristic::default();
        let step = Step::default();
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let mut optimizer = Optimizer::new(heuristic, step, policy);
        let model = optimizer.optimize(model, parameters);
        for example in positives {
            let (label, _) = model.predict(&example);
            expect!(label).to(be_equal_to(Label::Positive));
        }
        for example in negatives {
            let (label, _) = model.predict(&example);
            expect!(label).to(be_equal_to(Label::Negative));
        }
    }
}
