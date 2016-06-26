pub mod owned;

use std::hash::Hash;

use example::nonlinear::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;
use problem::binary::Trait as ProblemTrait;

pub trait Trait {
    type Example: ExampleTrait;
    type Kernel: KernelTrait<Self::Example>;
    type Identifier: Eq + Hash + Clone;
    type Identifiers: IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

    fn new<P>(kernel: Self::Kernel, problem: &P) -> Self
        where P: ProblemTrait<Example = Self::Example>;
    fn new_with<P, I>(kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: ProblemTrait<Example = Self::Example>,
              I: IntoIterator<Item = (P::Identifier, f64)>;

    fn update<P, I>(self, kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: ProblemTrait<Example = Self::Example>,
              I: IntoIterator<Item = (P::Identifier, f64)>;

    fn bias(&self) -> f64;
    fn kernel(&self) -> &Self::Kernel;
    fn identifiers(&self) -> Self::Identifiers;
    fn support(&self, identifier: &Self::Identifier) -> &(Self::Example, f64);
}
