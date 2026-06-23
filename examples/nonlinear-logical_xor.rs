// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

use suvema::dense_vec;

use suvema::cache::hashmap::HashMapCache;
use suvema::heuristic::nonlinear::simple::SimpleHeuristic;
use suvema::kernel::rbf::RbfKernel;
use suvema::label::binary::Label;
use suvema::model::binary::nonlinear::borrowed::BorrowedNonlinearBinaryModel;
use suvema::optimizer::nonlinear::Optimizer as _;
use suvema::optimizer::nonlinear::smo::SmoOptimizer;
use suvema::parameters::nonlinear::NonlinearParameters;
use suvema::policy::nonlinear::simple::SimpleNonlinearPolicy;
use suvema::problem::binary::owned::OwnedBinaryProblem;
use suvema::step::nonlinear::smo::SmoStep;

fn main() {
    let mut optimizer = SmoOptimizer::new(
        SimpleHeuristic::default(),
        SmoStep::new(HashMapCache::default()),
        SimpleNonlinearPolicy::default(),
    );

    let problem = OwnedBinaryProblem::new(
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
        BorrowedNonlinearBinaryModel::default(&problem, RbfKernel::new(0.5)),
        NonlinearParameters::new(2, 1.0, 0.0001).unwrap(),
    );

    println!("{:?}", model);
}
