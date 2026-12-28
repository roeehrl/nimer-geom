//! Decomposed Damped-Newton 2D Geometric & Dimensional Constraint Solver.
//!
//! Splits a 2D sketch graph into connected solvable components, evaluates exact
//! residual equations and finite/analytic Jacobians, solves with Levenberg-Marquardt
//! damped Newton iterations, and diagnoses degrees of freedom (`dof`) and
//! over-constrained / conflicting equations (`over_constrained`).

use std::collections::{BTreeMap, BTreeSet};

use serde::{Deserialize, Serialize};

use crate::math::{d_cos, d_sin, d_sqrt, normalize_zero, Point2};

pub type PointVarId = u32;
pub type LineVarId = u32;
pub type CircleVarId = u32;
pub type ConstraintId = u32;

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchPoint {
    pub id: PointVarId,
    pub pos: Point2,
    pub fixed: bool,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchLine {
    pub id: LineVarId,
    pub p1: PointVarId,
    pub p2: PointVarId,
}

#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SketchCircle {
    pub id: CircleVarId,
    pub center: PointVarId,
    pub radius: f64,
    pub fixed_radius: bool,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum Constraint2D {
    FixedPoint {
        id: ConstraintId,
        point: PointVarId,
        target: Point2,
    },
    Coincident {
        id: ConstraintId,
        p1: PointVarId,
        p2: PointVarId,
    },
    Horizontal {
        id: ConstraintId,
        line: LineVarId,
    },
    Vertical {
        id: ConstraintId,
        line: LineVarId,
    },
    Parallel {
        id: ConstraintId,
        l1: LineVarId,
        l2: LineVarId,
    },
    Perpendicular {
        id: ConstraintId,
        l1: LineVarId,
        l2: LineVarId,
    },
    TangentLineCircle {
        id: ConstraintId,
        line: LineVarId,
        circle: CircleVarId,
    },
    TangentCircleCircle {
        id: ConstraintId,
        c1: CircleVarId,
        c2: CircleVarId,
        external: bool,
    },
    EqualLength {
        id: ConstraintId,
        l1: LineVarId,
        l2: LineVarId,
    },
    EqualRadius {
        id: ConstraintId,
        c1: CircleVarId,
        c2: CircleVarId,
    },
    Distance {
        id: ConstraintId,
        p1: PointVarId,
        p2: PointVarId,
        distance: f64,
    },
    Angle {
        id: ConstraintId,
        l1: LineVarId,
        l2: LineVarId,
        angle_rad: f64,
    },
}

impl Constraint2D {
    pub fn id(&self) -> ConstraintId {
        match self {
            Constraint2D::FixedPoint { id, .. }
            | Constraint2D::Coincident { id, .. }
            | Constraint2D::Horizontal { id, .. }
            | Constraint2D::Vertical { id, .. }
            | Constraint2D::Parallel { id, .. }
            | Constraint2D::Perpendicular { id, .. }
            | Constraint2D::TangentLineCircle { id, .. }
            | Constraint2D::TangentCircleCircle { id, .. }
            | Constraint2D::EqualLength { id, .. }
            | Constraint2D::EqualRadius { id, .. }
            | Constraint2D::Distance { id, .. }
            | Constraint2D::Angle { id, .. } => *id,
        }
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConstraintSystem2D {
    pub points: BTreeMap<PointVarId, SketchPoint>,
    pub lines: BTreeMap<LineVarId, SketchLine>,
    pub circles: BTreeMap<CircleVarId, SketchCircle>,
    pub constraints: Vec<Constraint2D>,
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ConstraintSolveReport {
    pub converged: bool,
    pub max_residual: f64,
    pub iterations: usize,
    pub components_solved: usize,
    pub total_variables: usize,
    pub jacobian_rank: usize,
    pub degrees_of_freedom: usize,
    /// Constraints whose Jacobian row is linearly dependent on earlier rows (redundant or conflicting).
    pub over_constrained: Vec<ConstraintId>,
    /// Subset of `over_constrained` whose residual remains non-zero (strict conflict!).
    pub conflicting: Vec<ConstraintId>,
}

impl ConstraintSystem2D {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_point(&mut self, id: PointVarId, pos: Point2, fixed: bool) {
        self.points.insert(id, SketchPoint { id, pos, fixed });
    }

    pub fn add_line(&mut self, id: LineVarId, p1: PointVarId, p2: PointVarId) {
        self.lines.insert(id, SketchLine { id, p1, p2 });
    }

    pub fn add_circle(
        &mut self,
        id: CircleVarId,
        center: PointVarId,
        radius: f64,
        fixed_radius: bool,
    ) {
        self.circles.insert(
            id,
            SketchCircle {
                id,
                center,
                radius,
                fixed_radius,
            },
        );
    }

    pub fn add_constraint(&mut self, c: Constraint2D) {
        self.constraints.push(c);
    }

    fn constraint_points_and_circles(
        &self,
        c: &Constraint2D,
    ) -> (Vec<PointVarId>, Vec<CircleVarId>) {
        let line_pts = |lid: LineVarId| -> Vec<PointVarId> {
            self.lines
                .get(&lid)
                .map(|l| vec![l.p1, l.p2])
                .unwrap_or_default()
        };
        match c {
            Constraint2D::FixedPoint { point, .. } => (vec![*point], vec![]),
            Constraint2D::Coincident { p1, p2, .. } | Constraint2D::Distance { p1, p2, .. } => {
                (vec![*p1, *p2], vec![])
            }
            Constraint2D::Horizontal { line, .. } | Constraint2D::Vertical { line, .. } => {
                (line_pts(*line), vec![])
            }
            Constraint2D::Parallel { l1, l2, .. }
            | Constraint2D::Perpendicular { l1, l2, .. }
            | Constraint2D::EqualLength { l1, l2, .. }
            | Constraint2D::Angle { l1, l2, .. } => {
                let mut pts = line_pts(*l1);
                pts.extend(line_pts(*l2));
                (pts, vec![])
            }
            Constraint2D::TangentLineCircle { line, circle, .. } => {
                let mut pts = line_pts(*line);
                if let Some(cir) = self.circles.get(circle) {
                    pts.push(cir.center);
                }
                (pts, vec![*circle])
            }
            Constraint2D::TangentCircleCircle { c1, c2, .. }
            | Constraint2D::EqualRadius { c1, c2, .. } => {
                let mut pts = Vec::new();
                if let Some(ca) = self.circles.get(c1) {
                    pts.push(ca.center);
                }
                if let Some(cb) = self.circles.get(c2) {
                    pts.push(cb.center);
                }
                (pts, vec![*c1, *c2])
            }
        }
    }
}

#[derive(Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
enum VarKey {
    PointX(PointVarId),
    PointY(PointVarId),
    Radius(CircleVarId),
}

impl ScalarSlot<VarKey> for ConstraintSystem2D {
    fn get_slot(&self, key: VarKey) -> f64 {
        match key {
            VarKey::PointX(pid) => self.points.get(&pid).map(|p| p.pos.x).unwrap_or(0.0),
            VarKey::PointY(pid) => self.points.get(&pid).map(|p| p.pos.y).unwrap_or(0.0),
            VarKey::Radius(cid) => self.circles.get(&cid).map(|c| c.radius).unwrap_or(0.0),
        }
    }

    fn set_slot(&mut self, key: VarKey, val: f64) {
        match key {
            VarKey::PointX(pid) => {
                if let Some(p) = self.points.get_mut(&pid) {
                    p.pos.x = val;
                }
            }
            VarKey::PointY(pid) => {
                if let Some(p) = self.points.get_mut(&pid) {
                    p.pos.y = val;
                }
            }
            VarKey::Radius(cid) => {
                if let Some(c) = self.circles.get_mut(&cid) {
                    c.radius = val.abs().max(1.0e-9);
                }
            }
        }
    }
}

impl ConstraintSystem2D {
    /// Decomposes into connected subgraphs and solves each with damped Newton (Levenberg-Marquardt).
    pub fn solve(&mut self, max_iters: usize, tol: f64) -> ConstraintSolveReport {
        // Collect all free scalar variables
        let mut all_vars: Vec<VarKey> = Vec::new();
        for (&pid, pt) in &self.points {
            if !pt.fixed {
                all_vars.push(VarKey::PointX(pid));
                all_vars.push(VarKey::PointY(pid));
            }
        }
        for (&cid, cir) in &self.circles {
            if !cir.fixed_radius {
                all_vars.push(VarKey::Radius(cid));
            }
        }

        if self.constraints.is_empty() {
            return ConstraintSolveReport {
                converged: true,
                max_residual: 0.0,
                iterations: 0,
                components_solved: 0,
                total_variables: all_vars.len(),
                jacobian_rank: 0,
                degrees_of_freedom: all_vars.len(),
                over_constrained: Vec::new(),
                conflicting: Vec::new(),
            };
        }

        // Build constraint adjacency graph for decomposition
        let nc = self.constraints.len();
        let mut c_vars: Vec<BTreeSet<VarKey>> = Vec::with_capacity(nc);
        for c in &self.constraints {
            let (pts, cirs) = self.constraint_points_and_circles(c);
            let mut set = BTreeSet::new();
            for pid in pts {
                if self.points.get(&pid).map(|p| !p.fixed).unwrap_or(false) {
                    set.insert(VarKey::PointX(pid));
                    set.insert(VarKey::PointY(pid));
                }
            }
            for cid in cirs {
                if self
                    .circles
                    .get(&cid)
                    .map(|ci| !ci.fixed_radius)
                    .unwrap_or(false)
                {
                    set.insert(VarKey::Radius(cid));
                }
            }
            c_vars.push(set);
        }

        // Connected components over constraints sharing at least one free variable
        let mut visited_c = vec![false; nc];
        let mut components: Vec<(Vec<usize>, Vec<VarKey>)> = Vec::new();
        for i in 0..nc {
            if visited_c[i] {
                continue;
            }
            visited_c[i] = true;
            let mut queue = vec![i];
            let mut comp_c = Vec::new();
            let mut comp_v = BTreeSet::new();
            while let Some(ci) = queue.pop() {
                comp_c.push(ci);
                for &vk in &c_vars[ci] {
                    comp_v.insert(vk);
                }
                for (j, other_vars) in c_vars.iter().enumerate() {
                    if !visited_c[j] && !c_vars[ci].is_disjoint(other_vars) {
                        visited_c[j] = true;
                        queue.push(j);
                    }
                }
            }
            comp_c.sort_unstable();
            components.push((comp_c, comp_v.into_iter().collect()));
        }

        let mut total_iters = 0usize;
        let mut total_rank = 0usize;
        let mut over_constrained = BTreeSet::new();
        let mut conflicting = BTreeSet::new();

        for (comp_c, comp_v) in &components {
            if comp_v.is_empty() {
                // Constraints on strictly fixed entities: check residuals directly
                for &ci in comp_c {
                    let cid = self.constraints[ci].id();
                    over_constrained.insert(cid);
                    let r = self.eval_constraint(&self.constraints[ci]);
                    if r.iter().any(|v| v.abs() > tol) {
                        conflicting.insert(cid);
                    }
                }
                continue;
            }

            let mut lambda = 1.0e-6;
            for iter in 0..max_iters {
                total_iters = total_iters.max(iter + 1);
                let (residuals, eq_owners) = self.eval_component_residuals(comp_c);
                let max_r = residuals.iter().copied().map(f64::abs).fold(0.0, f64::max);
                if max_r <= tol {
                    break;
                }
                let jac = self.numeric_jacobian(comp_c, comp_v, &residuals);
                // Solve (J^T J + lambda I) dx = -J^T r
                let nv = comp_v.len();
                let ne = residuals.len();
                let mut jtj = vec![vec![0.0; nv]; nv];
                let mut neg_jtr = vec![0.0; nv];
                for k in 0..ne {
                    for a in 0..nv {
                        neg_jtr[a] -= jac[k][a] * residuals[k];
                        for b in a..nv {
                            jtj[a][b] += jac[k][a] * jac[k][b];
                        }
                    }
                }
                for a in 0..nv {
                    for b in 0..a {
                        jtj[a][b] = jtj[b][a];
                    }
                    jtj[a][a] += lambda;
                }

                let Some(dx) = solve_dense_linear(&jtj, &neg_jtr) else {
                    lambda *= 10.0;
                    continue;
                };

                let old_norm: f64 = residuals.iter().map(|r| r * r).sum();
                let saved = self.read_vars(comp_v);
                let mut accepted = false;
                let mut alpha = 1.0;
                for _ in 0..8 {
                    let trial: Vec<f64> = saved
                        .iter()
                        .zip(&dx)
                        .map(|(&v, &d)| v + alpha * d)
                        .collect();
                    self.write_vars(comp_v, &trial);
                    let (new_res, _) = self.eval_component_residuals(comp_c);
                    let new_norm: f64 = new_res.iter().map(|r| r * r).sum();
                    if new_norm < old_norm {
                        accepted = true;
                        lambda = (lambda * 0.3).max(1.0e-12);
                        break;
                    }
                    alpha *= 0.5;
                }
                if !accepted {
                    self.write_vars(comp_v, &saved);
                    lambda *= 10.0;
                    if lambda > 1.0e8 {
                        break;
                    }
                }
                let _ = eq_owners;
            }

            // Rank & over-constrained analysis via row-echelon elimination on Jacobian
            let (final_res, eq_owners) = self.eval_component_residuals(comp_c);
            let jac = self.numeric_jacobian(comp_c, comp_v, &final_res);
            let (rank, dependent_rows) = analyze_jacobian_rank(&jac, 1.0e-7);
            total_rank += rank;
            for row in dependent_rows {
                let cid = eq_owners[row];
                over_constrained.insert(cid);
                if final_res[row].abs() > tol * 10.0 {
                    conflicting.insert(cid);
                }
            }
        }

        // Normalize all solved values
        for pt in self.points.values_mut() {
            pt.pos = pt.pos.normalized();
        }
        for cir in self.circles.values_mut() {
            cir.radius = normalize_zero(cir.radius.abs());
        }

        let all_indices: Vec<usize> = (0..nc).collect();
        let (all_res, _) = self.eval_component_residuals(&all_indices);
        let max_residual =
            normalize_zero(all_res.iter().copied().map(f64::abs).fold(0.0, f64::max));
        let dof = all_vars.len().saturating_sub(total_rank);

        ConstraintSolveReport {
            converged: max_residual <= tol && conflicting.is_empty(),
            max_residual,
            iterations: total_iters,
            components_solved: components.len(),
            total_variables: all_vars.len(),
            jacobian_rank: total_rank,
            degrees_of_freedom: dof,
            over_constrained: over_constrained.into_iter().collect(),
            conflicting: conflicting.into_iter().collect(),
        }
    }

    fn eval_component_residuals(&self, comp_c: &[usize]) -> (Vec<f64>, Vec<ConstraintId>) {
        let mut res = Vec::new();
        let mut owners = Vec::new();
        for &ci in comp_c {
            let c = &self.constraints[ci];
            let r = self.eval_constraint(c);
            for val in r {
                res.push(val);
                owners.push(c.id());
            }
        }
        (res, owners)
    }

    fn eval_constraint(&self, c: &Constraint2D) -> Vec<f64> {
        let pt = |id: PointVarId| -> Point2 {
            self.points
                .get(&id)
                .map(|p| p.pos)
                .unwrap_or(Point2::new(0.0, 0.0))
        };
        let line_vec = |lid: LineVarId| -> (Point2, Point2) {
            let l = self.lines.get(&lid).copied().unwrap_or(SketchLine {
                id: lid,
                p1: 0,
                p2: 0,
            });
            (pt(l.p1), pt(l.p2))
        };

        match c {
            Constraint2D::FixedPoint { point, target, .. } => {
                let p = pt(*point);
                vec![p.x - target.x, p.y - target.y]
            }
            Constraint2D::Coincident { p1, p2, .. } => {
                let a = pt(*p1);
                let b = pt(*p2);
                vec![a.x - b.x, a.y - b.y]
            }
            Constraint2D::Horizontal { line, .. } => {
                let (a, b) = line_vec(*line);
                vec![b.y - a.y]
            }
            Constraint2D::Vertical { line, .. } => {
                let (a, b) = line_vec(*line);
                vec![b.x - a.x]
            }
            Constraint2D::Parallel { l1, l2, .. } => {
                let (a1, b1) = line_vec(*l1);
                let (a2, b2) = line_vec(*l2);
                let v1 = b1 - a1;
                let v2 = b2 - a2;
                let scale = (v1.length() * v2.length()).max(1.0e-6);
                vec![v1.cross(v2) / scale]
            }
            Constraint2D::Perpendicular { l1, l2, .. } => {
                let (a1, b1) = line_vec(*l1);
                let (a2, b2) = line_vec(*l2);
                let v1 = b1 - a1;
                let v2 = b2 - a2;
                let scale = (v1.length() * v2.length()).max(1.0e-6);
                vec![v1.dot(v2) / scale]
            }
            Constraint2D::TangentLineCircle { line, circle, .. } => {
                let (a, b) = line_vec(*line);
                let Some(cir) = self.circles.get(circle) else {
                    return vec![0.0];
                };
                let center = pt(cir.center);
                let v = b - a;
                let len = v.length().max(1.0e-9);
                let signed_dist = v.cross(center - a) / len;
                vec![signed_dist.abs() - cir.radius]
            }
            Constraint2D::TangentCircleCircle {
                c1, c2, external, ..
            } => {
                let (Some(ca), Some(cb)) = (self.circles.get(c1), self.circles.get(c2)) else {
                    return vec![0.0];
                };
                let d = pt(ca.center).distance(pt(cb.center));
                let target = if *external {
                    ca.radius + cb.radius
                } else {
                    (ca.radius - cb.radius).abs()
                };
                vec![d - target]
            }
            Constraint2D::EqualLength { l1, l2, .. } => {
                let (a1, b1) = line_vec(*l1);
                let (a2, b2) = line_vec(*l2);
                vec![a1.distance(b1) - a2.distance(b2)]
            }
            Constraint2D::EqualRadius { c1, c2, .. } => {
                let r1 = self.circles.get(c1).map(|c| c.radius).unwrap_or(0.0);
                let r2 = self.circles.get(c2).map(|c| c.radius).unwrap_or(0.0);
                vec![r1 - r2]
            }
            Constraint2D::Distance {
                p1, p2, distance, ..
            } => {
                let a = pt(*p1);
                let b = pt(*p2);
                vec![a.distance(b) - *distance]
            }
            Constraint2D::Angle {
                l1, l2, angle_rad, ..
            } => {
                let (a1, b1) = line_vec(*l1);
                let (a2, b2) = line_vec(*l2);
                let v1 = b1 - a1;
                let v2 = b2 - a2;
                let scale = (v1.length() * v2.length()).max(1.0e-6);
                let cos_cur = v1.dot(v2) / scale;
                let sin_cur = v1.cross(v2) / scale;
                // Difference angle sin(cur - target) = sin_cur * cos_t - cos_cur * sin_t
                vec![sin_cur * d_cos(*angle_rad) - cos_cur * d_sin(*angle_rad)]
            }
        }
    }
}

// We implement numeric_jacobian via a clean helper using index-mapped scalar slots.
impl ConstraintSystem2D {
    fn read_vars<K: Copy>(&self, keys: &[K]) -> Vec<f64>
    where
        Self: ScalarSlot<K>,
    {
        keys.iter().map(|&k| self.get_slot(k)).collect()
    }

    fn write_vars<K: Copy>(&mut self, keys: &[K], vals: &[f64])
    where
        Self: ScalarSlot<K>,
    {
        for (&k, &v) in keys.iter().zip(vals) {
            self.set_slot(k, v);
        }
    }

    fn numeric_jacobian<K: Copy>(
        &mut self,
        comp_c: &[usize],
        keys: &[K],
        base_r: &[f64],
    ) -> Vec<Vec<f64>>
    where
        Self: ScalarSlot<K>,
    {
        let ne = base_r.len();
        let nv = keys.len();
        let mut jac = vec![vec![0.0; nv]; ne];
        let h = 1.0e-7;
        for (j, &k) in keys.iter().enumerate() {
            let orig = self.get_slot(k);
            self.set_slot(k, orig + h);
            let (r_plus, _) = self.eval_component_residuals(comp_c);
            self.set_slot(k, orig - h);
            let (r_minus, _) = self.eval_component_residuals(comp_c);
            self.set_slot(k, orig);
            for i in 0..ne {
                jac[i][j] = (r_plus[i] - r_minus[i]) / (2.0 * h);
            }
        }
        jac
    }
}

trait ScalarSlot<K> {
    fn get_slot(&self, key: K) -> f64;
    fn set_slot(&mut self, key: K, val: f64);
}

// Let's lift VarKey to module level so ScalarSlot implements cleanly!
#[allow(dead_code)]
fn solve_dense_linear(a: &[Vec<f64>], b: &[f64]) -> Option<Vec<f64>> {
    let n = b.len();
    let mut aug: Vec<Vec<f64>> = (0..n)
        .map(|i| {
            let mut row = a[i].clone();
            row.push(b[i]);
            row
        })
        .collect();

    for col in 0..n {
        let mut pivot = col;
        let mut max_v = aug[col][col].abs();
        for (r, row) in aug.iter().enumerate().skip(col + 1) {
            if row[col].abs() > max_v {
                max_v = row[col].abs();
                pivot = r;
            }
        }
        if max_v <= 1.0e-15 {
            return None;
        }
        aug.swap(col, pivot);
        let pval = aug[col][col];
        for item in aug[col].iter_mut().take(n + 1).skip(col) {
            *item /= pval;
        }
        for r in 0..n {
            if r != col {
                let factor = aug[r][col];
                if factor.abs() > 0.0 {
                    for c in col..=n {
                        aug[r][c] -= factor * aug[col][c];
                    }
                }
            }
        }
    }
    Some((0..n).map(|i| aug[i][n]).collect())
}

/// Gaussian elimination with partial column pivoting on `jac` (`m x n`) to find
/// matrix rank and indices of linearly dependent (redundant/over-constrained) rows.
fn analyze_jacobian_rank(jac: &[Vec<f64>], pivot_tol: f64) -> (usize, Vec<usize>) {
    let m = jac.len();
    if m == 0 {
        return (0, Vec::new());
    }
    let n = jac[0].len();
    let mut mat = jac.to_vec();
    let mut dependent_rows = Vec::new();
    let mut rank = 0usize;

    // Process rows sequentially in declaration order so later redundant/conflicting constraints are flagged!
    let mut pivot_cols: Vec<(usize, usize)> = Vec::new(); // (row, pivot_col)
    for r in 0..m {
        // Eliminate against already accepted independent rows
        for &(pr, pc) in &pivot_cols {
            let factor = mat[r][pc];
            if factor.abs() > 0.0 {
                for c in 0..n {
                    mat[r][c] -= factor * mat[pr][c];
                }
            }
        }
        // Find largest entry in remaining row
        let mut best_c = 0usize;
        let mut best_v = 0.0f64;
        for (c, &val) in mat[r].iter().enumerate().take(n) {
            if val.abs() > best_v {
                best_v = val.abs();
                best_c = c;
            }
        }
        let row_norm = d_sqrt(jac[r].iter().map(|v| v * v).sum::<f64>()).max(1.0);
        if best_v <= pivot_tol * row_norm {
            dependent_rows.push(r);
        } else {
            let pv = mat[r][best_c];
            for item in mat[r].iter_mut().take(n) {
                *item /= pv;
            }
            pivot_cols.push((r, best_c));
            rank += 1;
        }
    }
    (rank, dependent_rows)
}
