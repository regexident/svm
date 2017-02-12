use std::ops::MulAssign;

use example::linear::Trait as ExampleTrait;
use model::binary::linear::Trait as ModelTrait;
use policy::linear::Trait;

use gradient::linear::Gradient;
use policy::Action;

pub struct Policy {
    max_eta: f64,
    epoch: usize,
    max_epochs: usize,
}

impl Policy {
    #[inline]
    pub fn new(max_eta: f64, max_epochs: usize) -> Self {
        Policy {
            max_eta: max_eta,
            epoch: 0,
            max_epochs: max_epochs,
        }
    }
}

impl Default for Policy {
    fn default() -> Policy {
        Policy::new(0.1, 1000)
    }
}

impl<M> Trait<M> for Policy
    where M: ModelTrait,
          M::Example: ExampleTrait,
          <M::Example as ExampleTrait>::Weights: MulAssign<f64>
{
    #[inline]
    fn eval(&mut self,
            _model: &M,
            gradient: Option<Gradient<M::Example>>)
            -> Action<Option<Gradient<M::Example>>> {
        gradient.map_or(Action::Stop, |mut gradient| {
            let c: f64 = self.epoch as f64;
            let m: f64 = self.max_epochs as f64;
            let eta = self.max_eta * (1.0 - (c / m));
            gradient *= eta;
            self.epoch += 1;
            if self.epoch >= self.max_epochs {
                return Action::Stop;
            }
            Action::Continue(Some(gradient))
        })
    }
}
