pub mod linear;
pub mod nonlinear;

pub use model::Trait as ModelTrait;

use label::binary::Label as BinaryLabel;

pub trait Trait: ModelTrait
    where Self: ModelTrait<Label = BinaryLabel>
{
    fn margin(&self, example: &Self::Example) -> f64;
    fn predict(&self, example: &Self::Example) -> (BinaryLabel, f64) {
        let margin = self.margin(example);
        if margin > 0.0 {
            (BinaryLabel::Positive, margin.abs())
        } else {
            (BinaryLabel::Negative, margin.abs())
        }
    }
}
