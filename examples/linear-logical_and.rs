// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

use suvema::dense_vec;

use suvema::heuristic::linear::random::RandomHeuristic;
use suvema::label::binary::Label;
use suvema::model::binary::linear::borrowed::BorrowedLinearBinaryModel;
use suvema::optimizer::linear::LinearOptimizer as _;
use suvema::optimizer::linear::perceptron::PerceptronOptimizer;
use suvema::parameters::linear::LinearParameters;
use suvema::policy::linear::simple::SimpleLinearPolicy;
use suvema::problem::binary::owned::OwnedBinaryProblem;
use suvema::step::linear::perceptron::PerceptronStep;

fn main() {
    let mut optimizer = PerceptronOptimizer::new(
        RandomHeuristic,
        PerceptronStep::default(),
        SimpleLinearPolicy::default(),
    );

    let problem = OwnedBinaryProblem::new(
        (Label::Positive, vec![dense_vec![1.0, 1.0]]),
        (
            Label::Negative,
            vec![
                dense_vec![0.0, 0.0],
                dense_vec![0.0, 1.0],
                dense_vec![1.0, 0.0],
            ],
        ),
    );

    let model = optimizer.optimize(
        BorrowedLinearBinaryModel::default(&problem),
        LinearParameters::new(2, 1.0, 0.0001).unwrap(),
    );

    println!("{:?}", model);
}
