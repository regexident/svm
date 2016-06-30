#[macro_use(dense_vec)]
extern crate suvema;

#[cfg(test)]
#[macro_use(expect)]
extern crate expectest;

#[cfg(test)]
mod linear {
    use expectest::prelude::*;

    use std::iter::FromIterator;

    use suvema::example::linear::Trait as LinearExampleTrait;
    use suvema::model::binary::Trait as ModelTrait;
    use suvema::solver::linear::Trait as SolverTrait;

    use suvema::label::binary::Label;
    use suvema::vector::dense::Example;
    use suvema::gradient::linear::Gradient;
    use suvema::problem::binary::owned::Problem;
    use suvema::model::binary::linear::owned::Model;
    use suvema::solver::linear::perceptron::Solver;
    use suvema::step::linear::perceptron::Step;
    use suvema::policy::Action;
    use suvema::solver::linear::Error;
    use suvema::heuristic::linear::random::Heuristic;

    #[test]
    fn logical_and() {
        type E = Example<f64>;
        type M = Model<E>;
        type W = <E as LinearExampleTrait>::Weights;
        type G = Gradient<M>;

        let positives = vec![
            dense_vec![1.0, 1.0],
        ];
        let negatives = vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ];
        let problem = Problem::new(positives.clone(), negatives.clone());
        let c = 1.0;
        let heuristic = Heuristic::default();
        let step = Step::stochastic(c, heuristic);
        let mut solver = Solver::new(step);
        let max_epochs = 100;
        let mut epoch = 0;
        let result: Result<M, Error> = solver.solve(&problem, |_model: &M, mut gradient: G, _error: f64| {
            epoch += 1;
            let c: f64 = (epoch as u32).into();
            let m: f64 = (max_epochs as u32).into();
            let max_eta = 0.1;
            let eta = max_eta * 1.0 - (c / m);
            gradient.bias *= eta;
            gradient.weights *= eta;
            if epoch < 100 {
                Action::Continue(gradient)
            } else {
                Action::Stop
            }
        });
        let model = result.ok().unwrap();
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
