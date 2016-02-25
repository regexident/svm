pub mod linear;
pub mod nonlinear;

#[macro_use]
pub mod dense;

#[macro_use]
pub mod sparse;

use example::Trait as ExampleTrait;

pub trait Trait: ExampleTrait {}
