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

    use suvema::vector::dense::Example;
    use suvema::problem::binary::owned::Problem;
    use suvema::model::binary::linear::borrowed::Model;
    use suvema::label::binary::Label;
    use suvema::optimizer::linear::perceptron::Optimizer;
    use suvema::step::linear::perceptron::Step;
    use suvema::heuristic::linear::random::Heuristic;
    use suvema::policy::linear::constant::Policy;

    type TestExample = Example<f64>;
    type TestWeights = Example<f64>;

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
        let model = Model::with_problem(&problem);
        let c = 1.0;
        let tolerance = 0.0001;
        let max_eta = 0.1;
        let max_epochs = 1000;
        let policy = Policy::new(max_eta, max_epochs);
        let heuristic = Heuristic::default();
        let step = Step::stochastic(c, tolerance, heuristic);
        let mut optimizer = Optimizer::new(step);
        let model = optimizer.optimize(model, policy).unwrap();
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
