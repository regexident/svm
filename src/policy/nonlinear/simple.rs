use example::nonlinear::Trait as ExampleTrait;
use model::binary::nonlinear::optimizable::Trait as ModelTrait;
use policy::nonlinear::Trait;

use gradient::nonlinear::Gradient;
use policy::Action;

pub struct Policy {
    passes: usize,
    max_passes: usize,
}

impl Policy {
    #[inline]
    pub fn new(max_passes: usize) -> Self {
        Policy {
            passes: 0,
            max_passes: max_passes,
        }
    }
}

impl<M> Trait<M> for Policy
    where M: ModelTrait,
          M::Example: ExampleTrait
{
    #[inline]
    fn eval(&mut self,
            _model: &M,
            gradient: Option<Gradient<M::Identifier>>)
            -> Action<Option<Gradient<M::Identifier>>> {
        if gradient.is_none() {
            self.passes += 1;
        } else {
            self.passes = 0;
        }
        if self.passes >= self.max_passes {
            return Action::Stop;
        }
        Action::Continue(gradient)
    }
}
