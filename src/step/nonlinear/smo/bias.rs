// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at http://mozilla.org/MPL/2.0/.

pub struct Input {
    pub c: f64,
    pub bias: f64,
    pub signs: (f64, f64),
    pub margins: (f64, f64),
    pub alphas_old: (f64, f64),
    pub alphas_new: (f64, f64),
    pub kernels: (f64, f64, f64),
}

pub struct Output {
    pub bias: f64,
}

pub struct Bias;

impl Bias {
    #[cfg_attr(feature="flame_it", flame)]
    #[cfg_attr(feature="inline_it", inline)]
    pub fn calculate(input: Input) -> Option<Output> {
        let Input {
            c,
            bias,
            signs,
            margins,
            alphas_old,
            alphas_new,
            kernels,
        } = input;
        let (ii, ij, jj) = kernels;
        let alpha_i_delta = alphas_new.0 - alphas_old.0;
        let alpha_j_delta = alphas_new.1 - alphas_old.1;
        let bias_i = || {
            let product_ii = signs.0 * alpha_i_delta * ii;
            let product_ij = signs.1 * alpha_j_delta * ij;
            bias - (margins.0 - signs.0) - product_ii - product_ij
        };
        let bias_j = || {
            let product_ij = signs.0 * alpha_i_delta * ij;
            let product_jj = signs.1 * alpha_j_delta * jj;
            bias - (margins.1 - signs.1) - product_ij - product_jj
        };
        let bias = if alphas_new.0 > 0.0 && alphas_new.0 < c {
            bias_i()
        } else if alphas_new.1 > 0.0 && alphas_new.1 < c {
            bias_j()
        } else {
            0.5 * (bias_i() + bias_j())
        };
        Some(Output { bias: bias })
    }
}
