pub mod linear;
pub mod nonlinear;
pub mod dense;
pub mod sparse;

use example::Trait as ExampleTrait;

pub trait Trait: ExampleTrait {
    // type Values;
    // fn values(self) -> Self::Values;
}
