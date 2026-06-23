// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

extern crate suvema;

#[macro_use(dense_vec)]
extern crate vectors;

use std::iter::FromIterator;

use vectors::DenseVector;

use suvema::optimizer::nonlinear::Trait;
use suvema::dense_vec;

use suvema::cache::hashmap::Cache;
use suvema::dense_vec;
use suvema::heuristic::nonlinear::simple::Heuristic;
use suvema::dense_vec;
use suvema::kernel::rbf::Kernel;
use suvema::dense_vec;
use suvema::label::binary::Label;
use suvema::dense_vec;
use suvema::model::binary::nonlinear::borrowed::Model;
use suvema::dense_vec;
use suvema::optimizer::nonlinear::smo::Optimizer;
use suvema::dense_vec;
use suvema::parameters::nonlinear::Parameters;
use suvema::dense_vec;
use suvema::policy::nonlinear::simple::Policy;
use suvema::dense_vec;
use suvema::problem::binary::owned::Problem;
use suvema::dense_vec;
use suvema::step::nonlinear::smo::Step;
use suvema::dense_vec;

fn main() {
    let mut optimizer = Optimizer::new(
        Heuristic::default(),
        Step::new(Cache::default()),
        Policy::default(),
    );

    let problem = Problem::new(
        (Label::Positive, vec![dense_vec![1.0, 1.0]]),
        (
            Label::Negative,
            vec![
                // negative
                dense_vec![0.0, 0.0],
                dense_vec![0.0, 1.0],
                dense_vec![1.0, 0.0],
            ],
        ),
    );
    let model = optimizer.optimize(
        Model::default(&problem, Kernel::new(0.5)),
        Parameters::default(),
    );

    println!("{:?}", model);
}
