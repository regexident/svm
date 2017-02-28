// Any copyright is dedicated to the Public Domain.
// http://creativecommons.org/publicdomain/zero/1.0/

#![cfg_attr(feature="flame_it", feature(plugin, custom_attribute))]
#![cfg_attr(feature="flame_it", plugin(flamer))]

#![cfg_attr(feature="flame_it", flame)]

#[cfg(feature="flame_it")]
extern crate flame;

extern crate suvema;

#[macro_use(dense_vec)]
extern crate vectors;

#[cfg(feature="flame_it")]
use std::fs::File;

use std::iter::FromIterator;

use vectors::DenseVector;

use suvema::optimizer::linear::Trait;

use suvema::heuristic::linear::random::Heuristic;
use suvema::label::binary::Label;
use suvema::model::binary::linear::borrowed::Model;
use suvema::optimizer::linear::perceptron::Optimizer;
use suvema::parameters::linear::Parameters;
use suvema::policy::linear::simple::Policy;
use suvema::problem::binary::owned::Problem;
use suvema::step::linear::perceptron::Step;

#[cfg(feature = "flame_it")]
fn flame_it() {
    flame::dump_html(&mut File::create("out.html").unwrap()).unwrap();
    flame::dump_stdout();
}

// And this function only gets compiled if the target OS is *not* linux
#[cfg(not(feature = "flame_it"))]
fn flame_it() {

}

fn main() {
    let mut optimizer = Optimizer::new(
        Heuristic::default(),
        Step::default(),
        Policy::default()
    );

    let problem = Problem::new(
        (Label::Positive, vec![
            dense_vec![1.0, 1.0],
        ]),
        (Label::Negative, vec![
            dense_vec![0.0, 0.0],
            dense_vec![0.0, 1.0],
            dense_vec![1.0, 0.0],
        ])
    );

    let model = optimizer.optimize(
        Model::default(&problem),
        Parameters::default()
    );

    println!("{:?}", model);

    flame_it();
}
