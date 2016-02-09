pub mod linear;
pub mod nonlinear;

use kernel::Kernel as KernelTrait;
use label::Label as LabelTrait;
use example::Example as ExampleTrait;
use example::linear::Example as LinearExampleTrait;
use label::binary::Label as BinaryLabel;

pub trait Model: Sized {
    type Label: LabelTrait;
    type Example: ExampleTrait;
    fn labels(&self) -> (&Self::Label, &Self::Label);
    fn margin(&self, example: &Self::Example) -> f64;
    fn predict(&self, example: &Self::Example) -> &Self::Label {
        let labels = self.labels();
        if self.margin(example) > 0.0 {
            labels.0
        } else {
            labels.1
        }
    }
}

pub trait LinearModel: Sized {
    type Label: LabelTrait;
    type Example: LinearExampleTrait;
}
