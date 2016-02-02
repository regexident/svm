pub use std::ops::Not;

pub use label::Label as LabelTrait;
pub use label::HierarchicalLabel as HierarchicalLabelTrait;

#[derive(Clone, PartialEq, Eq, Debug)]
pub enum Label<T: Clone + Eq> {
    Inclusive(Vec<T>),
    Exclusive(Vec<T>)
}

impl<T> Label<T>
where T: Clone + Eq {
    pub fn path(&self) -> &Vec<T> {
        match *self {
            Label::Inclusive(ref path) => path,
            Label::Exclusive(ref path) => path,
        }
    }

    pub fn len(&self) -> usize {
        self.path().len()
    }

    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    // fn common_prefix<'a, I>(lhs: I, rhs: I) -> Vec<T>
    // where I: 'a + Iterator<Item=&'a T>, T: 'a {
    //     lhs.zip(rhs).take_while(|&(ref l, ref r)| {
    //         l == r
    //     }).map(|(v, _)| {
    //         v.clone()
    //     }).collect::<Vec<_>>()
    // }

    fn common(&self, rhs: &Self) -> Option<Self> {
        let some = match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) => Some((true, l, r)),
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => Some((false, l, r)),
            _ => None,
        };
        if let Some((inclusive, l, r)) = some {
            let common_path: Vec<_> = l.iter().zip(r.iter())
                                       .take_while(|&(ref l, ref r)| l == r)
                                       .map(|(v, _)| v.clone()).collect();
            if inclusive {
                Some(Label::Inclusive(common_path))
            } else {
                Some(Label::Exclusive(common_path))
            }
        } else {
            None
        }
    }
}

impl<T> LabelTrait for Label<T>
where T: Clone + Eq {
    fn is_member_of(&self, rhs: &Self) -> bool {
        if self.len() < rhs.len() {
            return false;
        }
        let (l_inclusive, r_inclusive, l_path, r_path) = match (self, rhs) {
            (&Label::Inclusive(ref l), &Label::Inclusive(ref r)) => (true, true, l, r),
            (&Label::Exclusive(ref l), &Label::Exclusive(ref r)) => (false, false, l, r),
            (&Label::Inclusive(ref l), &Label::Exclusive(ref r)) => (true, false, l, r),
            (&Label::Exclusive(ref l), &Label::Inclusive(ref r)) => (false, true, l, r),
        };
        let equal_path = l_path.iter().zip(r_path.iter()).fold(true, |flag, (l, r)| {
            flag & (l == r)
        });
        (l_inclusive != r_inclusive) ^ equal_path
    }
}

impl<T> HierarchicalLabelTrait for Label<T>
where T: Clone + Eq {
    fn parent(&self) -> Option<Self> {
        match *self {
            Label::Inclusive(ref path) => {
                path[..].split_last().map(|(_, path)| {
                    Label::Inclusive(path.to_owned())
                })
            },
            Label::Exclusive(ref path) => {
                path[..].split_last().map(|(_, path)| {
                    Label::Exclusive(path.to_owned())
                })
            },
        }
    }

    fn common_parent(&self, rhs: &Self) -> Option<Self> {
        if let Some(common) = self.common(rhs) {
            common.parent()
        } else {
            None
        }
    }

    fn is_parent_of(&self, rhs: &Self) -> bool {
        if let Some(common) = self.common(rhs) {
            (*self == common) && (self != rhs)
        } else {
            false
        }
    }

    fn is_child_of(&self, rhs: &Self) -> bool {
        rhs.is_parent_of(self)
    }
}

impl<T> Not for Label<T>
where T: Clone + Eq {
    type Output = Label<T>;
    fn not(self) -> Label<T> {
        match self {
            Label::Inclusive(path) => Label::Exclusive(path),
            Label::Exclusive(path) => Label::Inclusive(path),
        }
    }
}

#[cfg(test)]
mod test {
    use super::*;

    #[test]
    fn path() {
        let path = vec![1, 2, 3];
        assert_eq!(Label::Inclusive(path.clone()).path(), &path);
        assert_eq!(Label::Exclusive(path.clone()).path(), &path);
    }

    #[test]
    fn len() {
        assert_eq!((Label::Inclusive(vec![]) as Label<usize>).len(), 0);
        assert_eq!((Label::Exclusive(vec![]) as Label<usize>).len(), 0);

        assert_eq!(Label::Inclusive(vec![1]).len(), 1);
        assert_eq!(Label::Exclusive(vec![1]).len(), 1);

        assert_eq!(Label::Inclusive(vec![1, 2]).len(), 2);
        assert_eq!(Label::Exclusive(vec![1, 2]).len(), 2);
    }

    #[test]
    fn is_empty() {
        assert_eq!((Label::Inclusive(vec![]) as Label<usize>).is_empty(), true);
        assert_eq!((Label::Exclusive(vec![]) as Label<usize>).is_empty(), true);

        assert_eq!(Label::Inclusive(vec![1]).is_empty(), false);
        assert_eq!(Label::Exclusive(vec![1]).is_empty(), false);

        assert_eq!(Label::Inclusive(vec![1, 2]).is_empty(), false);
        assert_eq!(Label::Exclusive(vec![1, 2]).is_empty(), false);
    }

    #[test]
    fn debug() {
        assert_eq!(format!("{:?}", Label::Inclusive(vec![1, 2, 3])), "Inclusive([1, 2, 3])");
        assert_eq!(format!("{:?}", Label::Exclusive(vec![1, 2, 3])), "Exclusive([1, 2, 3])");
    }

    #[test]
    fn is_member_of() {
        let first = Label::Inclusive(vec![1, 2]);
        let second = Label::Inclusive(vec![3, 4]);
        let third = Label::Inclusive(vec![1, 2, 3]);
        let not_first = !first.clone();
        let not_second = !second.clone();
        let not_third = !third.clone();

        // should be member of themselves:
        assert_eq!(first.is_member_of(&first), true);
        assert_eq!(second.is_member_of(&second), true);

        // should not be members of others:
        assert_eq!(first.is_member_of(&second), false);
        assert_eq!(second.is_member_of(&first), false);

        // should be member of themselves:
        assert_eq!(not_first.is_member_of(&not_first), true);
        assert_eq!(not_second.is_member_of(&not_second), true);

        // should not be members of inverse variants:
        assert_eq!(not_first.is_member_of(&not_second), false);
        assert_eq!(not_second.is_member_of(&not_first), false);

        // should be members of parents:
        assert_eq!(third.is_member_of(&first), true);

        // should not be members of inverse parents:
        assert_eq!(third.is_member_of(&not_first), false);

        // should not be members of children:
        assert_eq!(first.is_member_of(&third), false);
        assert_eq!(first.is_member_of(&not_third), false);
    }

    #[test]
    fn parent() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);

        assert_eq!(third.parent(), Some(second.clone()));
        assert_eq!(second.parent(), Some(first.clone()));
        assert_eq!(first.parent(), None);
    }

    #[test]
    fn common() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should have common with parents:
        assert_eq!(third.common(&second), Some(second.clone()));

        // should have common with children:
        assert_eq!(second.common(&third), Some(second.clone()));

        // should have common with neighbors:
        assert_eq!(third.common(&fourth), Some(second.clone()));

        // should have common with empty label:
        assert_eq!(second.common(&first), Some(first.clone()));

        // should not have common parents with inverse variants:
        assert_eq!(third.common(&not_third), None);
    }

    #[test]
    fn common_parent() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should have common parent with parents:
        assert_eq!(third.common_parent(&second), Some(first.clone()));

        // should have common parent with children:
        assert_eq!(second.common_parent(&third), Some(first.clone()));

        // should have common parent with neighbors:
        assert_eq!(third.common_parent(&fourth), Some(first.clone()));

        // should not have common parent with empty label:
        assert_eq!(second.common_parent(&first), None);

        // should not have common parents with inverse variants:
        assert_eq!(third.common_parent(&not_third), None);
    }

    #[test]
    fn is_parent_of() {
        let first: Label<usize> = Label::Inclusive(vec![]);
        let second: Label<usize> = Label::Inclusive(vec![1]);
        let third: Label<usize> = Label::Inclusive(vec![1, 2]);
        let fourth: Label<usize> = Label::Inclusive(vec![1, 3]);
        let not_third: Label<usize> = Label::Exclusive(vec![1, 2]);

        // should not be parent of itself:
        assert_eq!(second.is_parent_of(&second), false);

        // neither should should empty label be parent of itself:
        assert_eq!(first.is_parent_of(&first), false);

        // should be parent of children:
        assert_eq!(second.is_parent_of(&third), true);

        // should not be parent of parent:
        assert_eq!(third.is_parent_of(&second), false);

        // should not be parent of neighbors:
        assert_eq!(third.is_parent_of(&fourth), false);

        // should not be parent of empty label:
        assert_eq!(second.is_parent_of(&first), false);

        // empty label should be parent of any other:
        assert_eq!(first.is_parent_of(&second), true);

        // should not be parents of inverse variants:
        assert_eq!(second.is_parent_of(&not_third), false);
    }

    #[test]
    fn not() {
        let first = Label::Inclusive(vec![1, 2]);
        let second = Label::Inclusive(vec![3, 4]);
        let not_first = !first.clone();
        let not_second = !second.clone();

        // should be member of others' exlusive variants:
        assert_eq!(first.is_member_of(&not_second), true);
        assert_eq!(second.is_member_of(&not_first), true);

        // should not be members of inverse variants:
        assert_eq!(first.is_member_of(&not_first), false);
        assert_eq!(second.is_member_of(&not_second), false);

        // should not be equal to their exlusive variants:
        assert_eq!(first == not_first, false);
        assert_eq!(second == not_second, false);

        // should be equal to their double-exlusive variants:
        assert_eq!(first == !not_first, true);
        assert_eq!(second == !not_second, true);
    }
}
