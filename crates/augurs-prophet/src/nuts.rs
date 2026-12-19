//! The No-U-Turn sampler (NUTS) with a diagonal metric, ported from Stan.
//!
//! This is Stan's `adapt_diag_e_nuts` sampler (Stan 2.37), run as CmdStan's
//! `sample` method runs it by default:
//!
//! - multinomial sampling from each trajectory, which is extended until the
//!   generalized no-U-turn criterion fails, a divergence (an energy error
//!   above 1000) occurs, or the tree is 10 levels deep;
//! - during warmup, dual-averaging adaptation of the step size towards an
//!   average acceptance statistic of 0.8, and windowed adaptation of the
//!   diagonal inverse metric (the regularized variances of the parameters):
//!   a 75 iteration initial buffer, windows of 25, 50, 100 and so on, and a
//!   50 iteration final buffer, with the step size re-initialized after each
//!   window.
//!
//! The random number generator differs from Stan's, so the draws do too, but
//! not their distribution. Stan's choices are kept, quirks included: when
//! warmup is too short for the three adaptation stages, Stan shrinks them to
//! 15%, 75% and 10% of it but never starts the first window, so the metric is
//! never adapted. CmdStan users get that, so we do too.

use rand::{Rng, RngExt};
use statrs::distribution::Normal;

use crate::optimizer::Error;

/// The negative log density, up to a constant, and its gradient.
///
/// Writes the gradient into its second argument and returns the value, or
/// `None` if the density can't be evaluated, which rejects the point.
pub(crate) trait Potential: FnMut(&[f64], &mut [f64]) -> Option<f64> {}

impl<F: FnMut(&[f64], &mut [f64]) -> Option<f64>> Potential for F {}

/// How to run a chain.
#[derive(Debug, Clone)]
pub(crate) struct Settings {
    /// Warmup (adaptation) iterations.
    pub(crate) warmup: u32,
    /// Sampling iterations, each of which gives a draw.
    pub(crate) samples: u32,
    /// The maximum depth of a trajectory's tree.
    pub(crate) max_depth: u32,
    /// The target average acceptance statistic of the step size adaptation.
    pub(crate) delta: f64,
}

impl Default for Settings {
    fn default() -> Self {
        Self {
            warmup: 1000,
            samples: 1000,
            max_depth: 10,
            delta: 0.8,
        }
    }
}

/// The output of a chain.
#[derive(Debug, Clone)]
pub(crate) struct Chain {
    /// The draws, one after another, each of `dims` values.
    pub(crate) draws: Vec<f64>,
    /// The mean of the potential over the draws.
    pub(crate) mean_potential: f64,
    /// How many sampling iterations ended in a divergence.
    pub(crate) divergences: u32,
    /// How many sampling iterations stopped at the maximum tree depth.
    pub(crate) max_depth_hits: u32,
    /// The adapted step size.
    pub(crate) stepsize: f64,
    /// The number of leapfrog steps taken while sampling.
    pub(crate) n_leapfrog: u64,
}

/// A chain during warmup.
pub(crate) struct Warmup<P, R> {
    nuts: Nuts<P, R>,
    stepsize: StepsizeAdaptation,
    metric: VarAdaptation,
    /// The potential after each warmup iteration so far.
    potentials: Vec<f64>,
}

/// Start a chain at `init`.
pub(crate) fn start<P: Potential, R: Rng>(
    potential: P,
    rng: R,
    init: &[f64],
    settings: &Settings,
) -> Result<Warmup<P, R>, Error> {
    let dims = init.len();
    let mut nuts = Nuts::new(potential, rng, init, settings.max_depth);
    // Like Stan, reject an initial point where the density can't be evaluated.
    nuts.update_potential_gradient();
    if !nuts.z.v.is_finite() {
        return Err(Error::static_str(
            "the log density of the initial parameters is not finite",
        ));
    }

    // CmdStan's default initial step size, 1, sets the adaptation's mu.
    let stepsize = StepsizeAdaptation::new(10.0_f64.ln(), settings.delta);
    let metric = VarAdaptation::new(dims, settings.warmup, 75, 50, 25);
    nuts.init_stepsize()?;
    Ok(Warmup {
        nuts,
        stepsize,
        metric,
        potentials: Vec::with_capacity(settings.warmup as usize),
    })
}

impl<P: Potential, R: Rng> Warmup<P, R> {
    /// Run warmup until `iterations` iterations have run in all, or warmup
    /// is over.
    pub(crate) fn run(&mut self, iterations: u32, settings: &Settings) -> Result<(), Error> {
        let Self {
            nuts,
            stepsize,
            metric,
            potentials,
        } = self;
        while potentials.len() < iterations.min(settings.warmup) as usize {
            let accept_stat = nuts.transition();
            stepsize.learn_stepsize(&mut nuts.nom_epsilon, accept_stat);
            if metric.learn_variance(&mut nuts.inv_metric, &nuts.z.q)? {
                nuts.init_stepsize()?;
                stepsize.mu = (10.0 * nuts.nom_epsilon).ln();
                stepsize.restart();
            }
            potentials.push(nuts.z.v);
        }
        Ok(())
    }

    /// The mean of the potential over the last `n` warmup iterations.
    fn recent_potential(&self, n: usize) -> f64 {
        let recent = &self.potentials[self.potentials.len().saturating_sub(n)..];
        recent.iter().sum::<f64>() / recent.len() as f64
    }

    /// Finish warmup, then draw the samples.
    pub(crate) fn finish(mut self, settings: &Settings) -> Result<Chain, Error> {
        self.run(settings.warmup, settings)?;
        let Self {
            mut nuts, stepsize, ..
        } = self;
        stepsize.complete_adaptation(&mut nuts.nom_epsilon);

        let dims = nuts.z.q.len();
        let mut chain = Chain {
            draws: Vec::with_capacity(settings.samples as usize * dims),
            mean_potential: 0.0,
            divergences: 0,
            max_depth_hits: 0,
            stepsize: nuts.nom_epsilon,
            n_leapfrog: 0,
        };
        for _ in 0..settings.samples {
            nuts.transition();
            chain.draws.extend_from_slice(&nuts.z.q);
            chain.mean_potential += nuts.z.v;
            chain.divergences += u32::from(nuts.divergent);
            chain.max_depth_hits += u32::from(nuts.depth >= nuts.max_depth);
            chain.n_leapfrog += u64::from(nuts.n_leapfrog);
        }
        chain.mean_potential /= f64::from(settings.samples);
        Ok(chain)
    }
}

/// Move each chain whose potential over its last `n` warmup iterations is
/// higher on average than the lowest chain's by more than `margin`, to the
/// position of that chain, keeping its own step size and random numbers.
/// Returns the chains moved.
///
/// A moved chain's estimate of the metric starts again, so that it doesn't
/// include draws from where the chain was. Before the first adaptation
/// window, at the end of Stan's initial stage of warmup, there are none, but
/// with less than 150 warmup iterations that stage is shorter.
///
/// A chain can settle in a region of much lower density than the others
/// find, and stay there: a local mode, or a ridge it can't leave in a
/// reasonable number of steps. Moving it early in warmup lets it adapt to,
/// and sample, the region the other chains found instead. Warmup draws are
/// discarded, so this doesn't change the distribution being sampled.
pub(crate) fn rescue<P: Potential, R: Rng>(
    chains: &mut [Warmup<P, R>],
    n: usize,
    margin: f64,
) -> Vec<usize> {
    let recent: Vec<f64> = chains.iter().map(|c| c.recent_potential(n)).collect();
    let Some(best) = (0..chains.len()).min_by(|&a, &b| recent[a].total_cmp(&recent[b])) else {
        return vec![];
    };
    let q = chains[best].nuts.z.q.clone();
    let moved: Vec<usize> = (0..chains.len())
        .filter(|&i| recent[i] - recent[best] > margin)
        .collect();
    for &i in &moved {
        let chain = &mut chains[i];
        chain.nuts.z.q.copy_from_slice(&q);
        chain.nuts.update_potential_gradient();
        chain.metric.estimator.restart();
    }
    moved
}

/// A point in phase space: a position, a momentum, and the potential and its
/// gradient at the position.
#[derive(Debug, Clone)]
struct Point {
    q: Vec<f64>,
    p: Vec<f64>,
    g: Vec<f64>,
    v: f64,
}

impl Point {
    fn copy_from(&mut self, other: &Self) {
        self.q.copy_from_slice(&other.q);
        self.p.copy_from_slice(&other.p);
        self.g.copy_from_slice(&other.g);
        self.v = other.v;
    }
}

/// The state of a chain: `base_nuts`, `base_hmc`, `diag_e_metric` and
/// `expl_leapfrog` in Stan.
struct Nuts<P, R> {
    potential: P,
    rng: R,
    normal: Normal,
    z: Point,
    /// Whether `z`'s potential and gradient are out of date.
    stale: bool,
    inv_metric: Vec<f64>,
    nom_epsilon: f64,
    epsilon: f64,
    max_depth: u32,
    max_delta_h: f64,
    depth: u32,
    divergent: bool,
    n_leapfrog: u32,
}

/// One end of a subtree: the momentum there, and the momentum transformed
/// by the inverse metric ("sharp").
struct End {
    p: Vec<f64>,
    p_sharp: Vec<f64>,
}

impl End {
    fn zeros(n: usize) -> Self {
        Self {
            p: vec![0.0; n],
            p_sharp: vec![0.0; n],
        }
    }

    fn copy_from(&mut self, other: &Self) {
        self.p.copy_from_slice(&other.p);
        self.p_sharp.copy_from_slice(&other.p_sharp);
    }
}

/// A trajectory being built: its initial energy, the direction it's being
/// extended in, and its running totals.
struct Totals {
    h0: f64,
    sign: f64,
    n_leapfrog: u32,
    sum_metro_prob: f64,
}

impl<P: Potential, R: Rng> Nuts<P, R> {
    fn new(potential: P, rng: R, init: &[f64], max_depth: u32) -> Self {
        let n = init.len();
        Self {
            potential,
            rng,
            normal: Normal::standard(),
            z: Point {
                q: init.to_vec(),
                p: vec![0.0; n],
                g: vec![0.0; n],
                v: 0.0,
            },
            stale: true,
            inv_metric: vec![1.0; n],
            nom_epsilon: 1.0,
            epsilon: 1.0,
            max_depth,
            max_delta_h: 1000.0,
            depth: 0,
            divergent: false,
            n_leapfrog: 0,
        }
    }

    fn update_potential_gradient(&mut self) {
        self.z.v = (self.potential)(&self.z.q, &mut self.z.g).unwrap_or(f64::INFINITY);
        self.stale = false;
    }

    fn hamiltonian(&self, z: &Point) -> f64 {
        let kinetic: f64 = (z.p.iter().zip(&self.inv_metric))
            .map(|(p, m)| p * m * p)
            .sum();
        0.5 * kinetic + z.v
    }

    /// The Hamiltonian at the current point, with NaN as infinity.
    fn energy(&self) -> f64 {
        let h = self.hamiltonian(&self.z);
        if h.is_nan() {
            f64::INFINITY
        } else {
            h
        }
    }

    fn p_sharp(&self, p: &[f64], out: &mut [f64]) {
        for ((o, p), m) in out.iter_mut().zip(p).zip(&self.inv_metric) {
            *o = m * p;
        }
    }

    fn sample_p(&mut self) {
        for (p, m) in self.z.p.iter_mut().zip(&self.inv_metric) {
            *p = self.rng.sample(self.normal) / m.sqrt();
        }
    }

    /// A leapfrog step of size `epsilon`.
    fn evolve(&mut self, epsilon: f64) {
        let z = &mut self.z;
        for (p, g) in z.p.iter_mut().zip(&z.g) {
            *p -= 0.5 * epsilon * g;
        }
        for ((q, p), m) in z.q.iter_mut().zip(&z.p).zip(&self.inv_metric) {
            *q += epsilon * m * p;
        }
        self.update_potential_gradient();
        let z = &mut self.z;
        for (p, g) in z.p.iter_mut().zip(&z.g) {
            *p -= 0.5 * epsilon * g;
        }
    }

    /// `base_hmc::init_stepsize`: double or halve the step size until the
    /// acceptance probability of one step crosses 0.8.
    fn init_stepsize(&mut self) -> Result<(), Error> {
        let z_init = self.z.clone();
        if self.z.q.is_empty() {
            self.nom_epsilon = f64::NAN;
            return Ok(());
        }
        if self.nom_epsilon == 0.0 || self.nom_epsilon > 1e7 || self.nom_epsilon.is_nan() {
            return Ok(());
        }
        let threshold = 0.8_f64.ln();
        let mut delta_h = || {
            self.sample_p();
            self.update_potential_gradient();
            let h0 = self.hamiltonian(&self.z);
            self.evolve(self.nom_epsilon);
            h0 - self.energy()
        };
        let direction = if delta_h() > threshold { 1 } else { -1 };
        loop {
            self.z.copy_from(&z_init);
            let delta_h = {
                self.sample_p();
                self.update_potential_gradient();
                let h0 = self.hamiltonian(&self.z);
                self.evolve(self.nom_epsilon);
                h0 - self.energy()
            };
            // Stan stops when the comparison is false, including when
            // `delta_h` is NaN.
            let keep_going = if direction == 1 {
                delta_h > threshold
            } else {
                delta_h < threshold
            };
            if !keep_going {
                break;
            }
            self.nom_epsilon *= if direction == 1 { 2.0 } else { 0.5 };
            if self.nom_epsilon > 1e7 {
                return Err(Error::static_str(
                    "Posterior is improper. Please check your model.",
                ));
            }
            if self.nom_epsilon == 0.0 {
                return Err(Error::static_str(
                    "No acceptably small step size could be found. \
                     Perhaps the posterior is not continuous?",
                ));
            }
        }
        self.z.copy_from(&z_init);
        self.stale = true;
        Ok(())
    }

    /// `base_nuts::transition`: move to a new point, returning the average
    /// acceptance probability over the trajectory.
    fn transition(&mut self) -> f64 {
        let n = self.z.q.len();
        self.epsilon = self.nom_epsilon;
        self.sample_p();
        if self.stale {
            self.update_potential_gradient();
        }

        let mut z_fwd = self.z.clone();
        let mut z_bck = z_fwd.clone();
        let mut z_sample = z_fwd.clone();
        let mut z_propose = z_fwd.clone();

        let mut start = End::zeros(n);
        start.p.copy_from_slice(&self.z.p);
        self.p_sharp(&self.z.p, &mut start.p_sharp);
        // The forward and backward ends of the forward and backward subtrees.
        let mut fwd_fwd = End::zeros(n);
        let mut fwd_bck = End::zeros(n);
        let mut bck_fwd = End::zeros(n);
        let mut bck_bck = End::zeros(n);
        for end in [&mut fwd_fwd, &mut fwd_bck, &mut bck_fwd, &mut bck_bck] {
            end.copy_from(&start);
        }

        // The momentum summed along the trajectory.
        let mut rho = self.z.p.clone();
        let mut rho_fwd = vec![0.0; n];
        let mut rho_bck = vec![0.0; n];
        let mut rho_extended = vec![0.0; n];
        // The log sum of the states' weights, offset by H0.
        let mut log_sum_weight = 0.0;
        let mut totals = Totals {
            h0: self.hamiltonian(&self.z),
            sign: 1.0,
            n_leapfrog: 0,
            sum_metro_prob: 0.0,
        };

        self.depth = 0;
        self.divergent = false;
        while self.depth < self.max_depth {
            rho_fwd.fill(0.0);
            rho_bck.fill(0.0);
            let subtree = if self.rng.random::<f64>() > 0.5 {
                // Extend the trajectory forward.
                self.z.copy_from(&z_fwd);
                rho_bck.copy_from_slice(&rho);
                bck_fwd.copy_from(&fwd_fwd);
                totals.sign = 1.0;
                let subtree = self.build_tree(
                    self.depth,
                    &mut z_propose,
                    &mut fwd_bck,
                    &mut fwd_fwd,
                    &mut rho_fwd,
                    &mut totals,
                );
                z_fwd.copy_from(&self.z);
                subtree
            } else {
                // Extend the trajectory backward.
                self.z.copy_from(&z_bck);
                rho_fwd.copy_from_slice(&rho);
                fwd_bck.copy_from(&bck_bck);
                totals.sign = -1.0;
                let subtree = self.build_tree(
                    self.depth,
                    &mut z_propose,
                    &mut bck_fwd,
                    &mut bck_bck,
                    &mut rho_bck,
                    &mut totals,
                );
                z_bck.copy_from(&self.z);
                subtree
            };
            let Some(log_sum_weight_subtree) = subtree else {
                break;
            };

            // Sample from the new subtree.
            self.depth += 1;
            if log_sum_weight_subtree > log_sum_weight
                || self.rng.random::<f64>() < (log_sum_weight_subtree - log_sum_weight).exp()
            {
                z_sample.copy_from(&z_propose);
            }
            log_sum_weight = log_sum_exp(log_sum_weight, log_sum_weight_subtree);

            // Stop when the no-U-turn criterion fails, around the merged
            // subtrees and between them.
            for ((r, b), f) in rho.iter_mut().zip(&rho_bck).zip(&rho_fwd) {
                *r = b + f;
            }
            let mut persist = criterion(&bck_bck.p_sharp, &fwd_fwd.p_sharp, &rho);
            add(&rho_bck, &fwd_bck.p, &mut rho_extended);
            persist &= criterion(&bck_bck.p_sharp, &fwd_bck.p_sharp, &rho_extended);
            add(&rho_fwd, &bck_fwd.p, &mut rho_extended);
            persist &= criterion(&bck_fwd.p_sharp, &fwd_fwd.p_sharp, &rho_extended);
            if !persist {
                break;
            }
        }

        self.n_leapfrog = totals.n_leapfrog;
        self.z.copy_from(&z_sample);
        totals.sum_metro_prob / f64::from(totals.n_leapfrog)
    }

    /// `base_nuts::build_tree`: build a subtree of the given depth from the
    /// current point, in the direction of `totals.sign`. If it's valid (no
    /// divergence, and the no-U-turn criterion holds within it), return the
    /// log of its states' summed weights.
    ///
    /// `beg` and `end` receive the subtree's first and last momenta, `rho`
    /// accumulates its summed momentum, and `z_propose` its sampled point.
    ///
    /// Stan accumulates the weights into an argument instead, but always
    /// passes one that starts at zero weight, so this is equivalent.
    fn build_tree(
        &mut self,
        depth: u32,
        z_propose: &mut Point,
        beg: &mut End,
        end: &mut End,
        rho: &mut [f64],
        totals: &mut Totals,
    ) -> Option<f64> {
        let n = rho.len();
        if depth == 0 {
            self.evolve(totals.sign * self.epsilon);
            totals.n_leapfrog += 1;
            let h = self.energy();
            if h - totals.h0 > self.max_delta_h {
                self.divergent = true;
            }
            totals.sum_metro_prob += if totals.h0 - h > 0.0 {
                1.0
            } else {
                (totals.h0 - h).exp()
            };
            z_propose.copy_from(&self.z);
            self.p_sharp(&self.z.p, &mut beg.p_sharp);
            end.p_sharp.copy_from_slice(&beg.p_sharp);
            for (r, p) in rho.iter_mut().zip(&self.z.p) {
                *r += p;
            }
            beg.p.copy_from_slice(&self.z.p);
            end.p.copy_from_slice(&self.z.p);
            return (!self.divergent).then_some(totals.h0 - h);
        }

        // The initial subtree.
        let mut init_end = End::zeros(n);
        let mut rho_init = vec![0.0; n];
        let log_sum_weight_init = self.build_tree(
            depth - 1,
            z_propose,
            beg,
            &mut init_end,
            &mut rho_init,
            totals,
        )?;

        // The final subtree.
        let mut z_propose_final = self.z.clone();
        let mut final_beg = End::zeros(n);
        let mut rho_final = vec![0.0; n];
        let log_sum_weight_final = self.build_tree(
            depth - 1,
            &mut z_propose_final,
            &mut final_beg,
            end,
            &mut rho_final,
            totals,
        )?;

        // Multinomial sample from the right subtree.
        let log_sum_weight_subtree = log_sum_exp(log_sum_weight_init, log_sum_weight_final);
        if log_sum_weight_final > log_sum_weight_subtree
            || self.rng.random::<f64>() < (log_sum_weight_final - log_sum_weight_subtree).exp()
        {
            z_propose.copy_from(&z_propose_final);
        }

        let mut rho_subtree = vec![0.0; n];
        add(&rho_init, &rho_final, &mut rho_subtree);
        for (r, s) in rho.iter_mut().zip(&rho_subtree) {
            *r += s;
        }
        // The no-U-turn criterion around the merged subtrees, and between them.
        let mut persist = criterion(&beg.p_sharp, &end.p_sharp, &rho_subtree);
        add(&rho_init, &final_beg.p, &mut rho_subtree);
        persist &= criterion(&beg.p_sharp, &final_beg.p_sharp, &rho_subtree);
        add(&rho_final, &init_end.p, &mut rho_subtree);
        persist &= criterion(&init_end.p_sharp, &end.p_sharp, &rho_subtree);
        persist.then_some(log_sum_weight_subtree)
    }
}

fn criterion(p_sharp_minus: &[f64], p_sharp_plus: &[f64], rho: &[f64]) -> bool {
    dot(p_sharp_plus, rho) > 0.0 && dot(p_sharp_minus, rho) > 0.0
}

fn dot(a: &[f64], b: &[f64]) -> f64 {
    a.iter().zip(b).map(|(a, b)| a * b).sum()
}

fn add(a: &[f64], b: &[f64], out: &mut [f64]) {
    for ((o, a), b) in out.iter_mut().zip(a).zip(b) {
        *o = a + b;
    }
}

/// `log(exp(a) + exp(b))`, as Stan computes it.
fn log_sum_exp(a: f64, b: f64) -> f64 {
    if a == f64::NEG_INFINITY {
        return b;
    }
    if a == f64::INFINITY && b == f64::INFINITY {
        return f64::INFINITY;
    }
    if a > b {
        a + (b - a).exp().ln_1p()
    } else {
        b + (a - b).exp().ln_1p()
    }
}

/// Stan's `stepsize_adaptation`: Nesterov dual averaging of the log step size.
struct StepsizeAdaptation {
    counter: f64,
    s_bar: f64,
    x_bar: f64,
    mu: f64,
    delta: f64,
    gamma: f64,
    kappa: f64,
    t0: f64,
}

impl StepsizeAdaptation {
    fn new(mu: f64, delta: f64) -> Self {
        Self {
            counter: 0.0,
            s_bar: 0.0,
            x_bar: 0.0,
            mu,
            delta,
            gamma: 0.05,
            kappa: 0.75,
            t0: 10.0,
        }
    }

    fn restart(&mut self) {
        self.counter = 0.0;
        self.s_bar = 0.0;
        self.x_bar = 0.0;
    }

    fn learn_stepsize(&mut self, epsilon: &mut f64, adapt_stat: f64) {
        self.counter += 1.0;
        let adapt_stat = adapt_stat.min(1.0);
        let eta = 1.0 / (self.counter + self.t0);
        self.s_bar = (1.0 - eta) * self.s_bar + eta * (self.delta - adapt_stat);
        let x = self.mu - self.s_bar * self.counter.sqrt() / self.gamma;
        let x_eta = self.counter.powf(-self.kappa);
        self.x_bar = (1.0 - x_eta) * self.x_bar + x_eta * x;
        *epsilon = x.exp();
    }

    fn complete_adaptation(&self, epsilon: &mut f64) {
        if self.counter > 0.0 {
            *epsilon = self.x_bar.exp();
        }
    }
}

/// Stan's `var_adaptation` and `windowed_adaptation`: estimate the
/// variances of the parameters over windows of warmup iterations.
///
/// Stan's counters are unsigned, so its `init_buffer + window - 1` is
/// `u32::MAX` while the window is unset; here it's `-1`, which is just as
/// unreachable.
#[derive(Debug)]
struct VarAdaptation {
    num_warmup: i64,
    init_buffer: i64,
    term_buffer: i64,
    base_window: i64,
    window_counter: i64,
    next_window: i64,
    window_size: i64,
    estimator: Welford,
}

impl VarAdaptation {
    fn new(
        dims: usize,
        num_warmup: u32,
        init_buffer: u32,
        term_buffer: u32,
        base_window: u32,
    ) -> Self {
        let mut adaptation = Self {
            num_warmup: 0,
            init_buffer: 0,
            term_buffer: 0,
            base_window: 0,
            window_counter: 0,
            next_window: 0,
            window_size: 0,
            estimator: Welford::new(dims),
        };
        adaptation.restart();
        let (num_warmup, init_buffer, term_buffer, base_window) = (
            i64::from(num_warmup),
            i64::from(init_buffer),
            i64::from(term_buffer),
            i64::from(base_window),
        );
        if num_warmup < 20 {
            // No variance estimation.
            return adaptation;
        }
        if init_buffer + base_window + term_buffer > num_warmup {
            // Stan's 15%/75%/10% split, without the restart that would set
            // up the first window.
            adaptation.num_warmup = num_warmup;
            adaptation.init_buffer = (0.15 * num_warmup as f64) as i64;
            adaptation.term_buffer = (0.10 * num_warmup as f64) as i64;
            adaptation.base_window = num_warmup - (adaptation.init_buffer + adaptation.term_buffer);
            return adaptation;
        }
        adaptation.num_warmup = num_warmup;
        adaptation.init_buffer = init_buffer;
        adaptation.term_buffer = term_buffer;
        adaptation.base_window = base_window;
        adaptation.restart();
        adaptation
    }

    fn restart(&mut self) {
        self.window_counter = 0;
        self.window_size = self.base_window;
        self.next_window = self.init_buffer + self.window_size - 1;
    }

    fn adaptation_window(&self) -> bool {
        self.window_counter >= self.init_buffer
            && self.window_counter < self.num_warmup - self.term_buffer
            && self.window_counter != self.num_warmup
    }

    fn end_adaptation_window(&self) -> bool {
        self.window_counter == self.next_window && self.window_counter != self.num_warmup
    }

    fn compute_next_window(&mut self) {
        let last = self.num_warmup - self.term_buffer - 1;
        if self.next_window == last {
            return;
        }
        self.window_size *= 2;
        self.next_window = self.window_counter + self.window_size;
        if self.next_window == last {
            return;
        }
        // If the following window would overrun the adaptation stage,
        // stretch this one to its end.
        if self.next_window + 2 * self.window_size >= self.num_warmup - self.term_buffer {
            self.next_window = last;
        }
    }

    /// Add `q` to the current window and, at the end of a window, update
    /// `var`, returning whether it did.
    fn learn_variance(&mut self, var: &mut [f64], q: &[f64]) -> Result<bool, Error> {
        if self.adaptation_window() {
            self.estimator.add_sample(q);
        }
        if self.end_adaptation_window() {
            self.compute_next_window();
            self.estimator.sample_variance(var);
            let n = self.estimator.n;
            for v in var.iter_mut() {
                *v = (n / (n + 5.0)) * *v + 1e-3 * (5.0 / (n + 5.0));
            }
            if var.iter().any(|v| !v.is_finite()) {
                return Err(Error::static_str(
                    "Numerical overflow in metric adaptation. This occurs when the \
                     sampler encounters extreme values on the unconstrained space; \
                     this may happen when the posterior density function is too \
                     wide or improper. There may be problems with your model \
                     specification.",
                ));
            }
            self.estimator.restart();
            self.window_counter += 1;
            return Ok(true);
        }
        self.window_counter += 1;
        Ok(false)
    }
}

/// Welford's online estimator of variances.
#[derive(Debug)]
struct Welford {
    n: f64,
    m: Vec<f64>,
    m2: Vec<f64>,
}

impl Welford {
    fn new(dims: usize) -> Self {
        Self {
            n: 0.0,
            m: vec![0.0; dims],
            m2: vec![0.0; dims],
        }
    }

    fn restart(&mut self) {
        self.n = 0.0;
        self.m.fill(0.0);
        self.m2.fill(0.0);
    }

    fn add_sample(&mut self, q: &[f64]) {
        self.n += 1.0;
        for ((m, m2), q) in self.m.iter_mut().zip(&mut self.m2).zip(q) {
            let delta = q - *m;
            *m += delta / self.n;
            *m2 += delta * (q - *m);
        }
    }

    /// Write the sample variances into `var`, if there are at least two samples.
    fn sample_variance(&self, var: &mut [f64]) {
        if self.n > 1.0 {
            for (v, m2) in var.iter_mut().zip(&self.m2) {
                *v = m2 / (self.n - 1.0);
            }
        }
    }
}

#[cfg(test)]
mod test {
    use rand::{rngs::StdRng, SeedableRng};

    use super::*;

    /// Run a chain of the sampler from `init`.
    fn sample<P: Potential, R: Rng>(
        potential: P,
        rng: R,
        init: &[f64],
        settings: &Settings,
    ) -> Result<Chain, Error> {
        start(potential, rng, init, settings)?.finish(settings)
    }

    /// The ends of the metric adaptation windows, as iteration numbers.
    fn window_ends(warmup: u32) -> Vec<i64> {
        let mut adaptation = VarAdaptation::new(1, warmup, 75, 50, 25);
        let mut var = [1.0];
        (0..i64::from(warmup))
            .filter(|_| adaptation.learn_variance(&mut var, &[0.0]).unwrap())
            .collect()
    }

    #[test]
    fn adaptation_windows_match_stan() {
        assert_eq!(window_ends(1000), vec![99, 149, 249, 449, 949]);
        assert_eq!(window_ends(150), vec![99]);
        assert_eq!(window_ends(300), vec![99, 149, 249]);
        // Too short: Stan never starts a window.
        assert!(window_ends(100).is_empty());
        assert!(window_ends(10).is_empty());
    }

    /// Sample independent normals with the given scales, returning each
    /// dimension's mean and variance over all chains.
    fn sample_normals(scales: &[f64], settings: &Settings) -> (Vec<f64>, Vec<f64>, Chain) {
        let precision: Vec<f64> = scales.iter().map(|s| 1.0 / (s * s)).collect();
        let potential = |q: &[f64], g: &mut [f64]| {
            let mut v = 0.0;
            for ((g, q), p) in g.iter_mut().zip(q).zip(&precision) {
                *g = q * p;
                v += 0.5 * q * q * p;
            }
            Some(v)
        };
        let init = vec![1.0; scales.len()];
        let chain = sample(potential, StdRng::seed_from_u64(42), &init, settings).unwrap();
        let dims = scales.len();
        let n = f64::from(settings.samples);
        let mean: Vec<f64> = (0..dims)
            .map(|d| chain.draws.iter().skip(d).step_by(dims).sum::<f64>() / n)
            .collect();
        let var = (0..dims)
            .map(|d| {
                let m = mean[d];
                chain
                    .draws
                    .iter()
                    .skip(d)
                    .step_by(dims)
                    .map(|x| (x - m).powi(2))
                    .sum::<f64>()
                    / (n - 1.0)
            })
            .collect();
        (mean, var, chain)
    }

    #[test]
    fn samples_normals() {
        let scales = [0.01, 1.0, 100.0];
        let settings = Settings {
            samples: 4000,
            ..Default::default()
        };
        let (mean, var, chain) = sample_normals(&scales, &settings);
        for ((m, v), s) in mean.iter().zip(&var).zip(scales) {
            // NUTS draws of a normal are nearly independent, so these are a
            // few standard errors.
            assert!(m.abs() < 0.1 * s, "mean {m} for scale {s}");
            assert!(
                (v / (s * s) - 1.0).abs() < 0.1,
                "variance {v} for scale {s}"
            );
        }
        assert_eq!(chain.divergences, 0);
        // The metric adapted to the scales, so the step size is near 1, not 0.01.
        assert!(chain.stepsize > 0.3, "step size {}", chain.stepsize);
    }

    /// A chain that settles in a much poorer mode than another is moved to
    /// the other's position, and then samples the better mode.
    #[test]
    fn rescue_moves_stuck_chains() {
        // Normal modes at 6 and -6 with standard deviation 0.5, the one at -6
        // 25 nats lower, with a barrier between them too high to cross.
        let potential = |q: &[f64], g: &mut [f64]| {
            let (a, b) = ((q[0] - 6.0) / 0.5, (q[0] + 6.0) / 0.5);
            let (va, vb) = (0.5 * a * a, 0.5 * b * b + 25.0);
            // -log(exp(-va) + exp(-vb)), and its derivative.
            let weight_a = 1.0 / (1.0 + (va - vb).exp());
            g[0] = (weight_a * a + (1.0 - weight_a) * b) / 0.5;
            Some(va.min(vb) - (-(va - vb).abs()).exp().ln_1p())
        };
        let settings = Settings {
            warmup: 150,
            samples: 100,
            ..Default::default()
        };
        let run = |rescue: bool| {
            let mut chains: Vec<_> = [6.0, -6.0]
                .into_iter()
                .zip(0..)
                .map(|(x, seed)| {
                    start(potential, StdRng::seed_from_u64(seed), &[x], &settings).unwrap()
                })
                .collect();
            for chain in &mut chains {
                chain.run(75, &settings).unwrap();
            }
            let moved = if rescue {
                super::rescue(&mut chains, 25, 20.0)
            } else {
                vec![]
            };
            let means: Vec<f64> = chains
                .into_iter()
                .map(|c| {
                    let draws = c.finish(&settings).unwrap().draws;
                    draws.iter().sum::<f64>() / draws.len() as f64
                })
                .collect();
            (moved, means)
        };
        let (_, means) = run(false);
        assert!(means[1] < -5.0, "the second chain left its mode: {means:?}");
        let (moved, means) = run(true);
        assert_eq!(moved, [1]);
        assert!(means.iter().all(|m| (m - 6.0).abs() < 0.5), "{means:?}");

        // With 100 warmup iterations, the first adaptation window starts at
        // iteration 15, so by iteration 50 each chain's estimate of the metric
        // has 35 draws. The moved chain's starts again.
        let settings = Settings {
            warmup: 100,
            ..settings
        };
        let mut chains: Vec<_> = [6.0, -6.0]
            .into_iter()
            .zip(0..)
            .map(|(x, seed)| {
                start(potential, StdRng::seed_from_u64(seed), &[x], &settings).unwrap()
            })
            .collect();
        for chain in &mut chains {
            chain.run(50, &settings).unwrap();
        }
        assert_eq!(super::rescue(&mut chains, 25, 20.0), [1]);
        assert_eq!(chains[0].metric.estimator.n, 35.0);
        assert_eq!(chains[1].metric.estimator.n, 0.0);
    }

    #[test]
    fn rejects_bad_initial_point() {
        let potential = |_: &[f64], _: &mut [f64]| None;
        let result = sample(
            potential,
            StdRng::seed_from_u64(0),
            &[0.0],
            &Settings::default(),
        );
        assert!(result.is_err());
    }

    #[test]
    fn log_sum_exp_matches_stan() {
        assert_eq!(log_sum_exp(f64::NEG_INFINITY, 1.0), 1.0);
        assert_eq!(log_sum_exp(f64::INFINITY, f64::INFINITY), f64::INFINITY);
        assert!((log_sum_exp(0.0, 0.0) - 2.0_f64.ln()).abs() < 1e-15);
        assert!((log_sum_exp(-1000.0, 0.0)).abs() < 1e-15);
    }
}
