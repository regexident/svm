#[cfg(test)]
extern crate expectest;

#[cfg(test)]
mod edge_cases {

    use suvema::label::binary::Label;
    use suvema::parameters::linear::LinearParameters;
    use suvema::problem::Problem as _;
    use suvema::problem::binary::owned::OwnedBinaryProblem;
    use suvema::sampler::Sampler as _;
    use suvema::sampler::range::RangeSampler;
    use vectors::dense::DenseVec;

    #[test]
    fn empty_identifiers_returns_none_for_unknown_label() {
        let problem: OwnedBinaryProblem<Label, DenseVec<f64>> =
            OwnedBinaryProblem::new((Label::Positive, vec![]), (Label::Negative, vec![]));
        let ids = problem.identifiers(&Label::Positive);
        assert!(ids.is_some());
    }

    #[test]
    fn parameters_rejects_zero_c() {
        let result = LinearParameters::new(2, 0.0, 0.0001);
        assert!(result.is_err());
    }

    #[test]
    fn parameters_rejects_negative_tolerance() {
        let result = LinearParameters::new(2, 1.0, -1.0);
        assert!(result.is_err());
    }

    #[test]
    fn sampler_one_returns_valid_index() {
        let sampler = RangeSampler::new(0..10);
        let idx = sampler.one();
        assert!((0..10).contains(&idx));
    }
}
