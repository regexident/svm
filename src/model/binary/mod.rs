pub mod linear;
pub mod nonlinear;

use example::Trait as ExampleTrait;

use label::binary::Label as BinaryLabel;

pub trait Trait: Sized {
    type Example: ExampleTrait;
    fn margin(&self, example: &Self::Example) -> f64;
    fn labels(&self) -> (&BinaryLabel, &BinaryLabel) {
        static LABELS: (BinaryLabel, BinaryLabel) = (BinaryLabel::Positive, BinaryLabel::Negative);
        (&LABELS.0, &LABELS.1)
    }
    fn predict(&self, example: &Self::Example) -> (&BinaryLabel, f64) {
        let labels = self.labels();
        let margin = self.margin(example);
        if margin > 0.0 {
            (labels.0, margin.abs())
        } else {
            (labels.1, margin.abs())
        }
    }
}
