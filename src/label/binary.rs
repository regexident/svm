pub use std::ops::Not;

pub use label::Label as LabelTrait;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Error {
    UnexpectedNanValue,
    UnexpectedZeroValue
}

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label {
    First, Second
}

impl Label {
    pub fn from_margin(value: f64) -> Result<Self, Error> {
        if value > 0.0 {
            Ok(Label::First)
        } else if value < 0.0 {
            Ok(Label::Second)
        } else if value == 0.0 {
            Err(Error::UnexpectedZeroValue)
        } else {
            Err(Error::UnexpectedNanValue)
        }
    }
}

impl LabelTrait for Label {
    fn is_member_of(&self, rhs: &Self) -> bool {
        self == rhs
    }
}

impl Not for Label {
    type Output = Self;
    fn not(self) -> Self::Output {
        match self {
            Label::First => Label::Second,
            Label::Second => Label::First,
        }
    }
}

impl Into<f64> for Label {
    fn into(self) -> f64 {
        match self {
            Label::First => 1.0,
            Label::Second => -1.0,
        }
    }
}

impl<'a> Into<f64> for &'a Label {
    fn into(self) -> f64 {
        match *self {
            Label::First => 1.0,
            Label::Second => -1.0,
        }
    }
}

#[cfg(test)]
mod test {
    use std::f64;
    use super::*;

    #[test]
    fn from_margin() {
        assert!(Label::from_margin(1.0) == Ok(Label::First));
        assert!(Label::from_margin(-1.0) == Ok(Label::Second));
        assert!(Label::from_margin(0.0) == Err(Error::UnexpectedZeroValue));
        assert!(Label::from_margin(f64::NAN) == Err(Error::UnexpectedNanValue));
    }

    #[test]
    fn debug() {
        assert_eq!(format!("{:?}", Label::First), "First");
        assert_eq!(format!("{:?}", Label::Second), "Second");
    }

    #[test]
    fn is_member_of() {
        assert_eq!(Label::First.is_member_of(&Label::First), true);
        assert_eq!(Label::Second.is_member_of(&Label::Second), true);

        assert_eq!(Label::First.is_member_of(&Label::Second), false);
        assert_eq!(Label::Second.is_member_of(&Label::First), false);
    }

    #[test]
    fn not() {
        // should not be member of their own exlusive variants:
        assert!(!Label::Second != Label::Second);
        assert!(!Label::First != Label::First);

        // should be member of others' exlusive variants:
        assert!(!Label::Second == Label::First);
        assert!(!Label::First == Label::Second);
    }

    #[test]
    fn into() {
        {
            let first: f64 = Label::First.into();
            let second: f64 = Label::Second.into();

            assert_eq!(first, 1.0);
            assert_eq!(second, -1.0);
        } {
            let first: f64 = (&Label::First).into();
            let second: f64 = (&Label::Second).into();

            assert_eq!(first, 1.0);
            assert_eq!(second, -1.0);
        }
    }
}
