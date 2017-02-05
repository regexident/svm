pub mod borrowed;
pub mod owned;

use example::nonlinear::Trait as ExampleTrait;
use kernel::Trait as KernelTrait;
use model::binary::Trait as ModelTrait;

pub trait Trait: ModelTrait
    where Self::Example: ExampleTrait
{
    type Kernel: KernelTrait<Self::Example>;

    fn bias(&self) -> f64;
    fn kernel(&self) -> &Self::Kernel;
}

pub mod optimizable {
    use example::nonlinear::Trait as ExampleTrait;
    use identifier::Trait as IdentifierTrait;
    use model::binary::nonlinear::Trait as NonlinearModelTrait;
    use model::binary::Trait as ModelTrait;

    use gradient::nonlinear::Gradient;
    use label::binary::Label as BinaryLabel;

    pub trait Trait: NonlinearModelTrait
        where Self::Example: ExampleTrait
    {
        type Identifier: IdentifierTrait;
        type Identifiers: Iterator<Item = Self::Identifier> + IntoIterator<Item = Self::Identifier> + ExactSizeIterator + Clone;

        fn update(&mut self, gradient: Gradient<Self::Identifier>);

        fn identifiers(&self) -> Self::Identifiers;
        fn identifiers_for(&self, label: &BinaryLabel) -> Self::Identifiers;
        fn label(&self, identifier: &Self::Identifier) -> BinaryLabel;
        fn example(&self, identifier: &Self::Identifier) -> &<Self as ModelTrait>::Example;
        fn alpha(&self, identifier: &Self::Identifier) -> f64;
    }
}
