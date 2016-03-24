pub mod owned;

use example::nonlinear::Trait as NonLinearExampleTrait;
use example_set::Trait as ExampleSetTrait;
use model::binary::Trait as BinaryModelTrait;
use kernel::Trait as KernelTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: NonLinearExampleTrait {
    type Kernel: KernelTrait<Self::Example>;
    type ExampleSet: ExampleSetTrait;

    fn new<I>(kernel: Self::Kernel) -> Self;
    fn new_with<I>(kernel: Self::Kernel, bias: f64, supports: Self::ExampleSet, alphas: I) -> Self
    where I: IntoIterator<Item=(<Self::ExampleSet as ExampleSetTrait>::Identifier, f64)>;

    fn bias(&self) -> f64;
    fn kernel(&self) -> &Self::Kernel;
    fn supports(&self) -> &Self::ExampleSet;
    fn alpha(&self, identifier: &<Self::ExampleSet as ExampleSetTrait>::Identifier) -> f64;
}
