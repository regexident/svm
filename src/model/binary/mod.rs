pub mod linear;
// pub mod nonlinear;

use label::binary::Label as BinaryLabel;

pub trait Trait: Sized {
    type Example;

    fn margin(&self, example: &Self::Example) -> f64;

    #[inline]
    fn predict(&self, example: &Self::Example) -> (BinaryLabel, f64) {
        let margin = self.margin(example);
        if margin > 0.0 {
            (BinaryLabel::Positive, margin.abs())
        } else {
            (BinaryLabel::Negative, margin.abs())
        }
    }
}
