#[macro_use(dense_vec)]
extern crate suvema;

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod linear {
    use expectest::prelude::*;

    use std::iter::FromIterator;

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
    use suvema::vector::dense::Vector;

    type TestExample = Vector<f64>;
    type TestWeights = Vector<f64>;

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
        let step = Step::new();
        let parameters = Parameters {
            batch_size: 2,
            c: 1.0,
            tolerance: 0.0001,
        };
        let mut optimizer = Optimizer::new(heuristic, step, parameters);
        let model = optimizer.optimize(model, policy);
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
