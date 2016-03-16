// #[macro_use(dense_vec)]
// extern crate suvema;
//
// #[cfg(test)]
// #[macro_use(expect)]
// extern crate expectest;
//
// #[cfg(test)]
// mod linear {
//     use expectest::prelude::*;
//
//     use std::iter::FromIterator;
//
//     use suvema::solver::linear::perceptron::Trait as SolverTrait;
//     use suvema::model::binary::Trait as ModelTrait;
//
//     use suvema::example::vector::dense::Example;
//     use suvema::example_set::owned::ExampleSet;
//     use suvema::problem::binary::owned::Problem;
//     use suvema::solver::linear::perceptron::step::gradient_descent::Step;
//     use suvema::solver::linear::perceptron::{Solver, Result, Action as SolverAction};
//     use suvema::model::binary::linear::owned::Model;
//     use suvema::label::binary::Label as BinaryLabel;
//
//     #[test]
//     fn logical_and() {
//         let positive_set = ExampleSet::new(vec![
//             dense_vec![1.0, 1.0],
//         ]);
//         let negative_set = ExampleSet::new(vec![
//             dense_vec![0.0, 0.0],
//             dense_vec![0.0, 1.0],
//             dense_vec![1.0, 0.0],
//         ]);
//         let problem = Problem::new(positive_set.clone(), negative_set.clone());
//         let step = Step::stochastic(1.0);
//         let mut solver = Solver::new(step);
//         let max_epochs = 100;
//         let result: Result<Model<Example<f64>>> = solver.solve(problem, max_epochs, |state| {
//             let c: f64 = (state.epoch as u32).into();
//             let m: f64 = (max_epochs as u32).into();
//             let eta = 1.0 - (c / m);
//             let momentum = 0.0;
//             SolverAction::Continue {
//                 eta: eta, momentum: momentum
//             }
//         });
//         let model = result.ok().unwrap();
//
//         for (_, example) in positive_set {
//             let (label, _) = model.predict(&example);
//             expect!(label).to(be_equal_to(BinaryLabel::Positive));
//         }
//
//         for (_, example) in negative_set {
//             let (label, _) = model.predict(&example);
//             expect!(label).to(be_equal_to(BinaryLabel::Negative));
//         }
//     }
// }
