//! Minimal 3D math: just what the engine and typical XR apps need.
//!
//! Conventions match OpenXR: right-handed, +Y up, -Z forward, meters.
//! Matrices are column-major (`cols[c][r]`), as GLSL expects.

use std::ops::{Add, Mul, Neg, Sub};

use openxr as xr;

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec2 {
    pub x: f32,
    pub y: f32,
}

impl Vec2 {
    pub const ZERO: Self = Self::new(0.0, 0.0);

    pub const fn new(x: f32, y: f32) -> Self {
        Self { x, y }
    }
}

impl Add for Vec2 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y)
    }
}

impl Sub for Vec2 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y)
    }
}

impl Mul<f32> for Vec2 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s)
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
#[repr(C)]
pub struct Vec3 {
    pub x: f32,
    pub y: f32,
    pub z: f32,
}

impl Vec3 {
    pub const ZERO: Self = Self::new(0.0, 0.0, 0.0);
    pub const X: Self = Self::new(1.0, 0.0, 0.0);
    pub const Y: Self = Self::new(0.0, 1.0, 0.0);
    pub const Z: Self = Self::new(0.0, 0.0, 1.0);

    pub const fn new(x: f32, y: f32, z: f32) -> Self {
        Self { x, y, z }
    }

    pub fn dot(self, o: Self) -> f32 {
        self.x * o.x + self.y * o.y + self.z * o.z
    }

    pub fn cross(self, o: Self) -> Self {
        Self::new(
            self.y * o.z - self.z * o.y,
            self.z * o.x - self.x * o.z,
            self.x * o.y - self.y * o.x,
        )
    }

    pub fn length(self) -> f32 {
        self.dot(self).sqrt()
    }

    pub fn normalize(self) -> Self {
        let len = self.length();
        if len > 0.0 { self * (1.0 / len) } else { self }
    }
}

impl Add for Vec3 {
    type Output = Self;
    fn add(self, o: Self) -> Self {
        Self::new(self.x + o.x, self.y + o.y, self.z + o.z)
    }
}

impl Sub for Vec3 {
    type Output = Self;
    fn sub(self, o: Self) -> Self {
        Self::new(self.x - o.x, self.y - o.y, self.z - o.z)
    }
}

impl Mul<f32> for Vec3 {
    type Output = Self;
    fn mul(self, s: f32) -> Self {
        Self::new(self.x * s, self.y * s, self.z * s)
    }
}

impl Neg for Vec3 {
    type Output = Self;
    fn neg(self) -> Self {
        Self::new(-self.x, -self.y, -self.z)
    }
}

impl From<xr::Vector3f> for Vec3 {
    fn from(v: xr::Vector3f) -> Self {
        Self::new(v.x, v.y, v.z)
    }
}

/// Unit quaternion rotation.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Quat {
    pub x: f32,
    pub y: f32,
    pub z: f32,
    pub w: f32,
}

impl Default for Quat {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Quat {
    pub const IDENTITY: Self = Self { x: 0.0, y: 0.0, z: 0.0, w: 1.0 };

    /// Rotation of `radians` around `axis` (normalized internally).
    pub fn from_axis_angle(axis: Vec3, radians: f32) -> Self {
        let a = axis.normalize();
        let (s, c) = (radians * 0.5).sin_cos();
        Self { x: a.x * s, y: a.y * s, z: a.z * s, w: c }
    }

    pub fn conjugate(self) -> Self {
        Self { x: -self.x, y: -self.y, z: -self.z, w: self.w }
    }

    pub fn rotate(self, v: Vec3) -> Vec3 {
        let q = Vec3::new(self.x, self.y, self.z);
        let t = q.cross(v) * 2.0;
        v + t * self.w + q.cross(t)
    }
}

impl Mul for Quat {
    type Output = Self;
    /// `a * b` applies `b` first, then `a`.
    fn mul(self, b: Self) -> Self {
        let a = self;
        Self {
            w: a.w * b.w - a.x * b.x - a.y * b.y - a.z * b.z,
            x: a.w * b.x + a.x * b.w + a.y * b.z - a.z * b.y,
            y: a.w * b.y - a.x * b.z + a.y * b.w + a.z * b.x,
            z: a.w * b.z + a.x * b.y - a.y * b.x + a.z * b.w,
        }
    }
}

impl From<xr::Quaternionf> for Quat {
    fn from(q: xr::Quaternionf) -> Self {
        Self { x: q.x, y: q.y, z: q.z, w: q.w }
    }
}

/// Rigid transform: rotation then translation.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Pose {
    pub position: Vec3,
    pub orientation: Quat,
}

impl Pose {
    pub const IDENTITY: Self = Self { position: Vec3::ZERO, orientation: Quat::IDENTITY };

    pub fn new(position: Vec3, orientation: Quat) -> Self {
        Self { position, orientation }
    }

    pub fn from_position(position: Vec3) -> Self {
        Self { position, orientation: Quat::IDENTITY }
    }

    /// Transforms a point from this pose's local space into its parent space.
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        self.orientation.rotate(p) + self.position
    }

    pub fn inverse(&self) -> Self {
        let inv = self.orientation.conjugate();
        Self { position: inv.rotate(-self.position), orientation: inv }
    }

    pub fn to_mat4(&self) -> Mat4 {
        Mat4::from_pose(self)
    }
}

impl From<xr::Posef> for Pose {
    fn from(p: xr::Posef) -> Self {
        Self { position: p.position.into(), orientation: p.orientation.into() }
    }
}

/// Column-major 4x4 matrix.
#[derive(Clone, Copy, Debug, PartialEq)]
#[repr(C)]
pub struct Mat4 {
    pub cols: [[f32; 4]; 4],
}

impl Default for Mat4 {
    fn default() -> Self {
        Self::IDENTITY
    }
}

impl Mat4 {
    pub const IDENTITY: Self = Self {
        cols: [[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]],
    };

    pub fn from_translation(t: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[3] = [t.x, t.y, t.z, 1.0];
        m
    }

    pub fn from_scale(s: Vec3) -> Self {
        let mut m = Self::IDENTITY;
        m.cols[0][0] = s.x;
        m.cols[1][1] = s.y;
        m.cols[2][2] = s.z;
        m
    }

    pub fn from_quat(q: Quat) -> Self {
        let (x, y, z, w) = (q.x, q.y, q.z, q.w);
        let (x2, y2, z2) = (x + x, y + y, z + z);
        let (xx, yy, zz) = (x * x2, y * y2, z * z2);
        let (xy, xz, yz) = (x * y2, x * z2, y * z2);
        let (wx, wy, wz) = (w * x2, w * y2, w * z2);
        Self {
            cols: [
                [1.0 - (yy + zz), xy + wz, xz - wy, 0.0],
                [xy - wz, 1.0 - (xx + zz), yz + wx, 0.0],
                [xz + wy, yz - wx, 1.0 - (xx + yy), 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
        }
    }

    pub fn from_pose(p: &Pose) -> Self {
        let mut m = Self::from_quat(p.orientation);
        m.cols[3] = [p.position.x, p.position.y, p.position.z, 1.0];
        m
    }

    /// Translation * rotation * scale.
    pub fn from_trs(t: Vec3, r: Quat, s: Vec3) -> Self {
        Self::from_pose(&Pose::new(t, r)) * Self::from_scale(s)
    }

    /// Vulkan projection (clip y down, depth 0..1) from an OpenXR view's asymmetric FOV.
    pub fn perspective_xr(fov: xr::Fovf, near: f32, far: f32) -> Self {
        let (l, r) = (fov.angle_left.tan(), fov.angle_right.tan());
        let (u, d) = (fov.angle_up.tan(), fov.angle_down.tan());
        let w = r - l;
        let h = d - u; // negative: flips Y for Vulkan
        Self {
            cols: [
                [2.0 / w, 0.0, 0.0, 0.0],
                [0.0, 2.0 / h, 0.0, 0.0],
                [(r + l) / w, (u + d) / h, -far / (far - near), -1.0],
                [0.0, 0.0, -(far * near) / (far - near), 0.0],
            ],
        }
    }
}

impl Mat4 {
    /// `self * (p, 1)`, dropping w (affine transforms).
    pub fn transform_point(&self, p: Vec3) -> Vec3 {
        let c = &self.cols;
        Vec3::new(
            c[0][0] * p.x + c[1][0] * p.y + c[2][0] * p.z + c[3][0],
            c[0][1] * p.x + c[1][1] * p.y + c[2][1] * p.z + c[3][1],
            c[0][2] * p.x + c[1][2] * p.y + c[2][2] * p.z + c[3][2],
        )
    }
}

impl Mul for Mat4 {
    type Output = Self;
    fn mul(self, b: Self) -> Self {
        let mut out = [[0.0f32; 4]; 4];
        for (c, col) in out.iter_mut().enumerate() {
            for (r, v) in col.iter_mut().enumerate() {
                *v = (0..4).map(|k| self.cols[k][r] * b.cols[c][k]).sum();
            }
        }
        Self { cols: out }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn close(a: Vec3, b: Vec3) -> bool {
        (a - b).length() < 1e-5
    }

    #[test]
    fn quat_rotates_like_matrix() {
        let q = Quat::from_axis_angle(Vec3::Y, std::f32::consts::FRAC_PI_2);
        assert!(close(q.rotate(Vec3::X), -Vec3::Z));
        let m = Mat4::from_quat(q);
        let c = m.cols[0];
        assert!(close(Vec3::new(c[0], c[1], c[2]), -Vec3::Z));
    }

    #[test]
    fn pose_inverse_roundtrip() {
        let p = Pose::new(Vec3::new(1.0, 2.0, 3.0), Quat::from_axis_angle(Vec3::new(1.0, 1.0, 0.0), 0.7));
        let v = Vec3::new(-0.3, 0.5, 2.0);
        assert!(close(p.inverse().transform_point(p.transform_point(v)), v));
        let m = p.to_mat4() * p.inverse().to_mat4();
        for c in 0..4 {
            for r in 0..4 {
                assert!((m.cols[c][r] - Mat4::IDENTITY.cols[c][r]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn projection_maps_near_far_to_vulkan_depth() {
        let a = 0.8f32;
        let fov = xr::Fovf { angle_left: -a, angle_right: a, angle_up: a, angle_down: -a };
        let p = Mat4::perspective_xr(fov, 0.1, 100.0);
        let clip = |z: f32, y: f32| {
            let c = p.cols;
            let (cy, cz, cw) = (c[1][1] * y + c[2][1] * z, c[2][2] * z + c[3][2], c[2][3] * z);
            (cy / cw, cz / cw)
        };
        let (_, near) = clip(-0.1, 0.0);
        let (_, far) = clip(-100.0, 0.0);
        assert!(near.abs() < 1e-5 && (far - 1.0).abs() < 1e-4);
        // +Y (up) in view space must land at negative clip Y in Vulkan.
        let (y, _) = clip(-1.0, 0.5);
        assert!(y < 0.0);
    }
}
