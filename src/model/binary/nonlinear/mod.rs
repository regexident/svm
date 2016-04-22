pub mod owned;

use std::hash::Hash;

pub use example::nonlinear::Trait as NonLinearExampleTrait;
pub use kernel::Trait as KernelTrait;
pub use model::binary::Trait as BinaryModelTrait;
pub use problem::binary::Trait as BinaryProblemTrait;

pub trait Trait: BinaryModelTrait
    where Self::Example: NonLinearExampleTrait
{
    type NonLinearExample: NonLinearExampleTrait;
    type Kernel: KernelTrait<Self::Example>;
    type Identifier: Eq + Hash + Clone;
    type Identifiers: IntoIterator<Item = Self::Identifier> + ExactSizeIterator;

    fn new<P>(kernel: Self::Kernel, problem: &P) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>;
    fn new_with<P, I>(kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>,
              I: IntoIterator<Item = (P::Identifier, f64)>;

    fn update<P, I>(self, kernel: Self::Kernel, problem: &P, bias: f64, supports: I) -> Self
        where P: BinaryProblemTrait<Example = Self::NonLinearExample>,
              I: IntoIterator<Item = (P::Identifier, f64)>;

    fn bias(&self) -> f64;
    fn kernel(&self) -> &Self::Kernel;
    fn identifiers(&self) -> Self::Identifiers;
    fn support(&self, identifier: &Self::Identifier) -> &(Self::Example, f64);
}
