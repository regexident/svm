pub mod linear;

#[derive(Clone, PartialEq, Debug)]
pub enum Action<S> {
    Continue(S),
    Stop,
}
