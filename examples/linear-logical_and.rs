// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

extern crate suvema;

#[macro_use(dense_vec)]
extern crate vectors;

use std::iter::FromIterator;

use vectors::DenseVector;

use suvema::optimizer::linear::Trait;
use suvema::dense_vec;

use suvema::heuristic::linear::random::Heuristic;
use suvema::dense_vec;
use suvema::label::binary::Label;
use suvema::dense_vec;
use suvema::model::binary::linear::borrowed::Model;
use suvema::dense_vec;
use suvema::optimizer::linear::perceptron::Optimizer;
use suvema::dense_vec;
use suvema::parameters::linear::Parameters;
use suvema::dense_vec;
use suvema::policy::linear::simple::Policy;
use suvema::dense_vec;
use suvema::problem::binary::owned::Problem;
use suvema::dense_vec;
use suvema::step::linear::perceptron::Step;
use suvema::dense_vec;

fn main() {
    let mut optimizer = Optimizer::new(Heuristic::default(), Step::default(), Policy::default());

    let problem = Problem::new(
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

    let model = optimizer.optimize(Model::default(&problem), Parameters::default());

    println!("{:?}", model);
}
