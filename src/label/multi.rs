pub use std::ops::Not;

pub use label::Label as LabelTrait;
pub use label::MultiLabel as MultiLabelTrait;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label<T: Clone + Eq> {
    Inclusive(T),
    Exclusive(T)
}

impl<T> LabelTrait for Label<T>
where T: Clone + Eq {
    fn is_member_of(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) => l == r,
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => l == r,
            (&Label::Inclusive(ref l), &Label::Exclusive(ref r)) => l != r,
            (&Label::Exclusive(ref l), &Label::Inclusive(ref r)) => l != r,
        }
    }
}

impl<T> MultiLabelTrait for Label<T>
where T: Clone + Eq {}

impl<T> Not for Label<T>
where T: Clone + Eq {
    type Output = Label<T>;
    fn not(self) -> Label<T> {
        match self {
            Label::Inclusive(value) => Label::Exclusive(value),
            Label::Exclusive(value) => Label::Inclusive(value),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn debug() {
        assert_eq!(format!("{:?}", Label::Inclusive(42)), "Inclusive(42)");
        assert_eq!(format!("{:?}", Label::Exclusive(42)), "Exclusive(42)");
    }

    #[test]
    fn is_member_of() {
        let first = Label::Inclusive(12);
        let second = Label::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should be member of themselves:
        assert_eq!(first.is_member_of(&first), true);
        assert_eq!(second.is_member_of(&second), true);

        // should not be members of others:
        assert_eq!(first.is_member_of(&second), false);
        assert_eq!(second.is_member_of(&first), false);

        // should be member of themselves:
        assert_eq!(not_first.is_member_of(&not_first), true);
        assert_eq!(not_second.is_member_of(&not_second), true);

        // should not be members of others:
        assert_eq!(not_first.is_member_of(&not_second), false);
        assert_eq!(not_second.is_member_of(&not_first), false);
    }

    #[test]
    fn not() {
        let first = Label::Inclusive(12);
        let second = Label::Inclusive(34);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should not be equal to their exlusive variants:
        assert_eq!(first == not_first, false);
        assert_eq!(second == not_second, false);

        // should be member of others' exlusive variants:
        assert_eq!(first.is_member_of(&not_second), true);
        assert_eq!(second.is_member_of(&not_first), true);

        // should not be members of inverse variants:
        assert_eq!(first.is_member_of(&not_first), false);
        assert_eq!(second.is_member_of(&not_second), false);
    }
}
