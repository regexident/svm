pub mod owned;

use example::vector::nonlinear::Trait as NonLinearExampleTrait;
use model::binary::Trait as BinaryModelTrait;
use kernel::Trait as KernelTrait;

pub trait Trait: BinaryModelTrait
where Self::Example: NonLinearExampleTrait {
    type Kernel: KernelTrait<Self::Example>;
    fn new(kernel: Self::Kernel, bias: f64, supports: Vec<(f64, Self::Example)>) -> Self;

    fn kernel(&self) -> &Self::Kernel;
    fn bias(&self) -> f64;
    fn supports(&self) -> &[(f64, Self::Example)];
}
