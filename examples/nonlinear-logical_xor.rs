// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

extern crate vectors;

#[macro_use(dense_vec)]
extern crate suvema;


use suvema::cache::hashmap::Cache;
use suvema::heuristic::nonlinear::simple::Heuristic;
use suvema::kernel::rbf::Kernel;
use suvema::label::binary::Label;
use suvema::model::binary::nonlinear::borrowed::Model;
use suvema::optimizer::nonlinear::smo::Optimizer;
use suvema::optimizer::nonlinear::Optimizer as _;
use suvema::parameters::nonlinear::Parameters;
use suvema::policy::nonlinear::simple::Policy;
use suvema::problem::binary::owned::Problem;
use suvema::step::nonlinear::smo::Step;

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
        Parameters::new(2, 1.0, 0.0001).unwrap(),
    );

    println!("{:?}", model);
}
